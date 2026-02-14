import jax
import jax.numpy as jnp

x = jnp.ones((3, 3))

if __name__ == "__main__":
    print(f"Available devices: {jax.devices()}")
    print(f"x lives on: {x.devices()}")
    assert len(jax.devices()) > 0
