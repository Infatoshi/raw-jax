import jax
import jax.numpy as jnp

@jax.jit
def bad_abs(x):
    return jnp.where(x > 0, x, -x)

if __name__ == "__main__":
    print(f"bad_abs(5.0) = {bad_abs(jnp.float32(5.0))}")
    print(f"bad_abs(-3.0) = {bad_abs(jnp.float32(-3.0))}")
    assert jnp.allclose(bad_abs(jnp.float32(-3.0)), 3.0)
