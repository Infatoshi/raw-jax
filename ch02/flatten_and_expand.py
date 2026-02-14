import jax.numpy as jnp

mat = jnp.array([[1, 2, 3], [4, 5, 6]])
flat = mat.flatten()

v = jnp.array([1, 2, 3])
row = jnp.expand_dims(v, axis=0)
col = jnp.expand_dims(v, axis=1)
row_alt = v[None, :]
col_alt = v[:, None]

if __name__ == "__main__":
    print(f"Matrix shape={mat.shape} -> flattened shape={flat.shape}")
    print(f"flat = {flat}")
    print(f"expand_dims(v, 0): {row}  shape={row.shape}")
    print(f"expand_dims(v, 1):\n{col}  shape={col.shape}")
    assert flat.shape == (6,)
    assert row.shape == (1, 3)
    assert col.shape == (3, 1)
    assert jnp.allclose(row, row_alt)
    assert jnp.allclose(col, col_alt)
