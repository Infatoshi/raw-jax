import jax
import jax.numpy as jnp

def dot(a, b):
    return jnp.dot(a, b)

pairwise_dot = jax.vmap(jax.vmap(dot, in_axes=(None, 0)), in_axes=(0, None))

if __name__ == "__main__":
    A = jax.random.normal(jax.random.key(0), (5, 3))
    B = jax.random.normal(jax.random.key(1), (4, 3))
    result = pairwise_dot(A, B)
    print(f"A{A.shape} x B{B.shape} -> pairwise dots: {result.shape}")
    assert result.shape == (5, 4)
    assert jnp.allclose(result, A @ B.T, atol=1e-5)
