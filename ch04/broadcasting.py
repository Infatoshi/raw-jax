import jax.numpy as jnp

mat = jnp.array([[1, 2, 3], [4, 5, 6]])
vec = jnp.array([10, 20, 30])
col = jnp.array([[100], [200]])

row_broadcast = mat + vec
col_broadcast = mat + col

a = jnp.array([1, 2, 3])
b = jnp.array([10, 20])
outer = a[:, None] * b[None, :]

if __name__ == "__main__":
    print(f"(2,3) + (3,):\n{row_broadcast}")
    print(f"(2,3) + (2,1):\n{col_broadcast}")
    print(f"Outer product (3,1)*(1,2):\n{outer}")
    assert row_broadcast.shape == (2, 3)
    assert col_broadcast.shape == (2, 3)
    assert outer.shape == (3, 2)
