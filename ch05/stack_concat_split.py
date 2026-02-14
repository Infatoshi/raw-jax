import jax.numpy as jnp

a = jnp.array([1, 2, 3])
b = jnp.array([4, 5, 6])
stacked = jnp.stack([a, b], axis=0)

x = jnp.array([[1, 2], [3, 4]])
y = jnp.array([[5, 6], [7, 8]])
cat_rows = jnp.concatenate([x, y], axis=0)
cat_cols = jnp.concatenate([x, y], axis=1)

big = jnp.arange(12).reshape(3, 4)
chunks = jnp.split(big, 3, axis=0)

if __name__ == "__main__":
    print(f"stack: {stacked.shape}\n{stacked}")
    print(f"concat axis=0: {cat_rows.shape}\n{cat_rows}")
    print(f"concat axis=1: {cat_cols.shape}\n{cat_cols}")
    print(f"split into {len(chunks)} chunks")
    assert stacked.shape == (2, 3)
    assert cat_rows.shape == (4, 2)
    assert cat_cols.shape == (2, 4)
    assert len(chunks) == 3
