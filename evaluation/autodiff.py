"""Autodifferentiation capability checks.

All cases require autodiff_capable=true. This module provides functions to
verify that a surrogate supports JAX/PyTorch autodiff and produces finite gradients.
"""

import numpy as np
from typing import Tuple, Optional, Callable, Any


def check_gradients(
    predict_fn: Callable,
    x_test: np.ndarray,
    backend: str = "jax"
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Check if predict_fn supports autodiff and produces finite gradients.

    Args:
        predict_fn: Prediction function that takes input x and returns scalar or vector output
        x_test: Test input, shape (d,) - single sample
        backend: "jax" or "pytorch"

    Returns:
        Tuple of (gradients_finite, gradient_norm, gradients)
        - gradients_finite: True if all gradient components are finite
        - gradient_norm: L2 norm of gradient vector
        - gradients: Gradient array, or None if autodiff failed

    Example:
        def predict(x):
            return model.predict(x[None, :])[0]  # x: (d,) → scalar

        finite, norm, grad = check_gradients(predict, x_test, backend="jax")
        if finite:
            print(f"Autodiff OK, grad_norm={norm:.2f}")
        else:
            print("Autodiff failed or produced NaN/Inf")
    """
    x_test = np.asarray(x_test)

    if backend == "jax":
        return _check_jax_gradients(predict_fn, x_test)
    elif backend == "pytorch":
        return _check_pytorch_gradients(predict_fn, x_test)
    else:
        raise ValueError(f"Unknown backend: {backend}. Use 'jax' or 'pytorch'.")


def _check_jax_gradients(predict_fn: Callable, x_test: np.ndarray) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Check JAX autodiff."""
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        return False, 0.0, None

    x_jax = jnp.array(x_test)
    # Integer inputs (for example uint8 pixel bitmaps) have no gradient in JAX: jax.grad raises
    # on them. Differentiate at the same point as floats. Float inputs are left as they are.
    if not jnp.issubdtype(x_jax.dtype, jnp.floating):
        x_jax = x_jax.astype(jnp.float32)

    # Define scalar objective (sum of outputs if predict_fn returns vector)
    def scalar_fn(x):
        out = predict_fn(x)
        if jnp.ndim(out) == 0:
            return out
        return jnp.sum(out)

    try:
        grad_fn = jax.grad(scalar_fn)
        grad_jax = grad_fn(x_jax)
        grad_np = np.array(grad_jax)

        finite = bool(np.all(np.isfinite(grad_np)))
        norm = float(np.linalg.norm(grad_np))

        return finite, norm, grad_np
    except Exception:
        return False, 0.0, None


def _check_pytorch_gradients(predict_fn: Callable, x_test: np.ndarray) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Check PyTorch autodiff."""
    try:
        import torch
    except ImportError:
        return False, 0.0, None

    x_torch = torch.tensor(x_test, requires_grad=True, dtype=torch.float64)

    try:
        out = predict_fn(x_torch)
        if out.ndim == 0:
            scalar_out = out
        else:
            scalar_out = torch.sum(out)

        scalar_out.backward()
        grad_torch = x_torch.grad

        if grad_torch is None:
            return False, 0.0, None

        grad_np = grad_torch.detach().cpu().numpy()

        finite = bool(np.all(np.isfinite(grad_np)))
        norm = float(np.linalg.norm(grad_np))

        return finite, norm, grad_np
    except Exception:
        return False, 0.0, None


def gradient_norm(
    predict_fn: Callable,
    x_test: np.ndarray,
    backend: str = "jax",
    ord: int = 2
) -> float:
    """Compute gradient norm (convenience wrapper).

    Args:
        predict_fn: Prediction function
        x_test: Test input, shape (d,)
        backend: "jax" or "pytorch"
        ord: Norm order (1, 2, inf)

    Returns:
        Gradient norm as a scalar float, or 0.0 if autodiff fails

    Example:
        grad_norm = gradient_norm(predict, x_test)
        if grad_norm > 1e-6:
            print("Gradient is non-zero (good)")
    """
    finite, _, grad = check_gradients(predict_fn, x_test, backend=backend)

    if not finite or grad is None:
        return 0.0

    return float(np.linalg.norm(grad, ord=ord))


def check_gradient_per_input(
    predict_fn: Callable,
    x_test: np.ndarray,
    input_names: Optional[list] = None,
    backend: str = "jax"
) -> dict:
    """Compute gradient w.r.t. each input dimension separately.

    Useful for debugging which inputs have zero gradient (inactive dimensions).

    Args:
        predict_fn: Prediction function
        x_test: Test input, shape (d,)
        input_names: Optional names for each input dimension
        backend: "jax" or "pytorch"

    Returns:
        Dictionary mapping input name/index → gradient value

    Example:
        grad_per_input = check_gradient_per_input(predict, x_test,
                                                   input_names=["volume", "dose"])
        # {"volume": 0.12, "dose": 0.34}
    """
    finite, _, grad = check_gradients(predict_fn, x_test, backend=backend)

    if not finite or grad is None:
        return {}

    d = len(grad)
    if input_names is None:
        input_names = [f"x{i}" for i in range(d)]
    elif len(input_names) != d:
        raise ValueError(f"input_names length {len(input_names)} != d {d}")

    return {name: float(grad[i]) for i, name in enumerate(input_names)}


def finite_difference_gradient(
    predict_fn: Callable,
    x_test: np.ndarray,
    epsilon: float = 1e-6
) -> np.ndarray:
    """Compute gradient via finite differences (for validation).

    Useful for checking that autodiff gradients are correct.

    Args:
        predict_fn: Prediction function (must return scalar)
        x_test: Test input, shape (d,)
        epsilon: Finite difference step size

    Returns:
        Gradient array, shape (d,)

    Example:
        grad_autodiff = check_gradients(predict, x)[2]
        grad_fd = finite_difference_gradient(predict, x)
        rel_error = np.linalg.norm(grad_autodiff - grad_fd) / np.linalg.norm(grad_fd)
        print(f"FD vs autodiff relative error: {rel_error:.2e}")
    """
    x_test = np.asarray(x_test, dtype=np.float64)
    d = len(x_test)

    def scalar_predict(x):
        out = predict_fn(x)
        if np.ndim(out) == 0:
            return float(out)
        return float(np.sum(out))

    grad = np.zeros(d)
    f0 = scalar_predict(x_test)

    for i in range(d):
        x_plus = x_test.copy()
        x_plus[i] += epsilon
        f_plus = scalar_predict(x_plus)
        grad[i] = (f_plus - f0) / epsilon

    return grad
