import numpy as np
import jax.numpy as jnp

np_x = np.array([1, 2, 3, 4, 5])
np_x[2] = 99

jnp_x = jnp.array([1, 2, 3, 4, 5])
jnp_y = jnp_x.at[2].set(99)

if __name__ == "__main__":
    print(f"NumPy after mutation: {np_x}")
    print(f"JAX original: {jnp_x}")
    print(f"JAX .at[2].set(99): {jnp_y}")
    assert np_x[2] == 99
    assert jnp_x[2] == 3
    assert jnp_y[2] == 99
