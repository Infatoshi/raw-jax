import jax.numpy as jnp

x = jnp.array([1, -2, 3, -4, 5])
mask = x > 0
filtered = x[mask]
abs_x = jnp.where(x > 0, x, -x)

if __name__ == "__main__":
    print(f"x = {x}")
    print(f"mask = {mask}")
    print(f"filtered = {filtered}")
    print(f"jnp.where(x > 0, x, -x) = {abs_x}")
    assert jnp.allclose(abs_x, jnp.array([1, 2, 3, 4, 5]))
