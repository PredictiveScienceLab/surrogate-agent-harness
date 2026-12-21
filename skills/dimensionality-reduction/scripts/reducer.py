"""VAE reducer — THE AGENT REPLACES THE FUNCTION BODIES BELOW.

This file is only needed when PCA is insufficient (too many components
for the target reconstruction NRMSE). For PCA, use pca.py directly —
it is fully deterministic and requires no agent input.

Defines: create_vae, fit, encode, decode, save_vae, load_vae.
All must be JAX-differentiable (encode and decode especially).
"""

import numpy as np


def create_vae(latent_dim, feature_shape, config):
    """Create encoder/decoder pair. Return (vae, vae_info dict).

    Args:
        latent_dim: int, size of the latent space.
        feature_shape: (p,) where p is the flattened feature dimension.
            run.py always passes flattened data, so this is a 1-tuple.
        config: dict with training hyperparameters.
    """
    raise NotImplementedError("Implement create_vae")


def fit(vae, Y_train, Y_val, config):
    """Train the VAE. Return (trained_vae, train_info dict)."""
    raise NotImplementedError("Implement fit")


def encode(vae, Y):
    """Encode high-dim to latent. Y: (n, p) flattened -> JAX array (n, latent_dim).

    Always return JAX arrays. run.py converts to NumPy when saving.
    """
    raise NotImplementedError("Implement encode")


def decode(vae, Z):
    """Decode latent to high-dim. Z: (n, latent_dim) -> JAX array (n, p).

    Always return JAX arrays. run.py converts to NumPy when saving.
    """
    raise NotImplementedError("Implement decode")


def save_vae(vae, vae_info, path):
    """Save the trained VAE to directory `path`."""
    import json
    from pathlib import Path as P
    P(path).mkdir(parents=True, exist_ok=True)
    P(path, "vae_info.json").write_text(json.dumps(vae_info, indent=2, default=str))
    raise NotImplementedError("Implement save_vae")


def load_vae(path):
    """Load a trained VAE from `path`."""
    raise NotImplementedError("Implement load_vae")
