import jax.numpy as jnp

a = jnp.array([1.0, 2.0, 3.0])
b = jnp.array([4.0, 5.0, 6.0])
A = jnp.array([[1, 2], [3, 4], [5, 6]], dtype=jnp.float32)
B = jnp.array([[1, 2, 3], [4, 5, 6]], dtype=jnp.float32)

dot = jnp.einsum('i,i->', a, b)
outer = jnp.einsum('i,j->ij', a, b)
matmul = jnp.einsum('ij,jk->ik', A, B)
transpose = jnp.einsum('ij->ji', A)

if __name__ == "__main__":
    print(f"dot product: {dot}")
    print(f"outer product:\n{outer}")
    print(f"matmul:\n{matmul}")
    print(f"transpose:\n{transpose}")
    assert jnp.allclose(dot, 32.0)
    assert jnp.allclose(matmul, A @ B)
