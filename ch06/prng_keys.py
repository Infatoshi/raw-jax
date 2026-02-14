import jax
import jax.numpy as jnp

key = jax.random.key(42)
r1 = jax.random.normal(key, shape=(3,))
r2 = jax.random.normal(key, shape=(3,))

if __name__ == "__main__":
    print(f"key: {key}")
    print(f"random.normal(key): {r1}")
    print(f"random.normal(key): {r2}")
    print(f"Same key -> same result: {jnp.allclose(r1, r2)}")
    assert jnp.allclose(r1, r2)
