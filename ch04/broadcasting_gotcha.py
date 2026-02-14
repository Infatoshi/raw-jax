import jax.numpy as jnp

data = jnp.ones((3, 3))
scale = jnp.array([1.0, 2.0, 3.0])

scaled_cols = data * scale
scaled_rows = data * scale[:, None]

if __name__ == "__main__":
    print(f"data * scale (scales columns):\n{scaled_cols}")
    print(f"data * scale[:, None] (scales rows):\n{scaled_rows}")
    assert jnp.allclose(scaled_cols[0], jnp.array([1., 2., 3.]))
    assert jnp.allclose(scaled_rows[:, 0], jnp.array([1., 2., 3.]))
