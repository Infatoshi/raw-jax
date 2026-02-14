import jax
import jax.numpy as jnp

key = jax.random.key(0)
key1, key2 = jax.random.split(key)
r1 = jax.random.normal(key1, shape=(3,))
r2 = jax.random.normal(key2, shape=(3,))

if __name__ == "__main__":
    print(f"key1 sample: {r1}")
    print(f"key2 sample: {r2}")
    print(f"Different: {not jnp.allclose(r1, r2)}")
    assert not jnp.allclose(r1, r2)
