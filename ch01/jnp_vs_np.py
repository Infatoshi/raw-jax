import numpy as np
import jax.numpy as jnp

np_arr = np.array([1.0, 2.0, 3.0])
jnp_arr = jnp.array([1.0, 2.0, 3.0])

if __name__ == "__main__":
    print(f"NumPy dtype:  {np_arr.dtype}")
    print(f"JAX dtype:    {jnp_arr.dtype}")
    print(f"NumPy sum:    {np.sum(np_arr)}")
    print(f"JAX sum:      {jnp.sum(jnp_arr)}")
    print(f"NumPy dot:    {np.dot(np_arr, np_arr)}")
    print(f"JAX dot:      {jnp.dot(jnp_arr, jnp_arr)}")
    assert np_arr.dtype == np.float64
    assert jnp_arr.dtype == jnp.float32
