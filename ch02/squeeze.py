import jax.numpy as jnp

x = jnp.zeros((1, 3, 1, 4))
squeezed_all = jnp.squeeze(x)
squeezed_0 = jnp.squeeze(x, axis=0)

if __name__ == "__main__":
    print(f"Original shape: {x.shape}")
    print(f"Squeeze all: {squeezed_all.shape}")
    print(f"Squeeze axis=0: {squeezed_0.shape}")
    assert squeezed_all.shape == (3, 4)
    assert squeezed_0.shape == (3, 1, 4)
