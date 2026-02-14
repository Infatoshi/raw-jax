import numpy as np
import jax.numpy as jnp

a = jnp.array([1.0, 2.0, 3.0])
b = jnp.array([4.0, 5.0, 6.0])
A = jnp.array([[1, 2], [3, 4]], dtype=jnp.float32)
B = jnp.array([[5, 6], [7, 8]], dtype=jnp.float32)

if __name__ == "__main__":
    print(f"a + b = {a + b}")
    print(f"a * b = {a * b}")
    print(f"dot(a, b) = {jnp.dot(a, b)}")
    print(f"A @ B =\n{A @ B}")
    assert jnp.allclose(a + b, jnp.array([5., 7., 9.]))
    assert jnp.allclose(jnp.dot(a, b), 32.0)
    assert jnp.allclose(A @ B, jnp.array([[19., 22.], [43., 50.]]))
