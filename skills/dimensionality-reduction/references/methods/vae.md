# Variational Autoencoder (VAE)

Use when PCA needs too many components (the data lies on a nonlinear manifold).

## Concept

A VAE learns a probabilistic encoding:
```
Encoder: Y → (μ, σ)   (high-dim → latent distribution parameters)
Sample:  Z ~ N(μ, σ²)
Decoder: Z → Y'        (latent → reconstructed)
Loss: reconstruction ||Y - Y'||² + KL divergence D_KL(q(Z|Y) || p(Z))
```

The KL term regularizes the latent space, making it smooth and continuous.
This is better than a plain autoencoder for generalization.

## When to Use

- PCA at the target NRMSE requires rank > 50.
- The data has nonlinear structure that PCA misses.
- You have enough training samples (hundreds+).

For most problems, PCA is sufficient. **Always run PCA first as a baseline.**

## Implementation in JAX (Equinox)

```python
import jax
import jax.numpy as jnp
import equinox as eqx

class VAE(eqx.Module):
    encoder_mu: eqx.nn.MLP
    encoder_logvar: eqx.nn.MLP
    decoder: eqx.nn.MLP

    def __init__(self, input_dim, latent_dim, width=128, depth=3, *, key):
        k1, k2, k3 = jax.random.split(key, 3)
        self.encoder_mu = eqx.nn.MLP(input_dim, latent_dim, width, depth,
                                      activation=jax.nn.silu, key=k1)
        self.encoder_logvar = eqx.nn.MLP(input_dim, latent_dim, width, depth,
                                          activation=jax.nn.silu, key=k2)
        self.decoder = eqx.nn.MLP(latent_dim, input_dim, width, depth,
                                   activation=jax.nn.silu, key=k3)

    def encode(self, y):
        """Return (mu, logvar)."""
        return self.encoder_mu(y), self.encoder_logvar(y)

    def reparameterize(self, mu, logvar, key):
        """Sample z = mu + eps * exp(0.5 * logvar)."""
        eps = jax.random.normal(key, mu.shape)
        return mu + eps * jnp.exp(0.5 * logvar)

    def decode(self, z):
        return self.decoder(z)

    def __call__(self, y, key):
        mu, logvar = self.encode(y)
        z = self.reparameterize(mu, logvar, key)
        return self.decode(z), mu, logvar


def vae_loss(vae, y, key, beta=1.0):
    """ELBO loss = reconstruction + beta * KL."""
    y_rec, mu, logvar = vae(y, key)
    recon = jnp.mean((y - y_rec) ** 2)
    kl = -0.5 * jnp.mean(1 + logvar - mu ** 2 - jnp.exp(logvar))
    return recon + beta * kl
```

At inference (for the surrogate), use the mean encoding (no sampling):
```python
def encode_deterministic(vae, Y):
    """For surrogate use: encode to mean (no sampling)."""
    mu, _ = jax.vmap(vae.encode)(Y)
    return mu
```

## Principles

- **Always compare against PCA.** If PCA at the same latent dim is comparable, use PCA.
- **Use PCA rank as a starting point** for the VAE latent dimension.
- **Beta-VAE**: tune beta (KL weight). For dimensionality reduction (reconstruction quality), use low beta (0.001–0.01). For generation (smooth latent space), use beta=1.0.
- **Normalize inputs**: For multi-field data, normalize per-field to unit variance before encoding (fit on VAE training split only). Single-field data is passed through without normalization.
- **Use smooth activations** (silu, tanh) for differentiability.

## Common Pitfalls

- **Overparameterized** relative to data size → overfitting.
- **Bottleneck too small** → information loss. Too large → no compression.
- **Posterior collapse** — KL goes to zero, decoder ignores Z. Reduce beta or use KL annealing.
- **Not comparing against PCA** — if PCA works, use PCA (simpler, deterministic, no training).
