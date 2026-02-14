import jax
import jax.numpy as jnp

key = jax.random.key(0)
samples = []
for i in range(4):
    key, subkey = jax.random.split(key)
    samples.append(jax.random.normal(subkey, shape=(2,)))

if __name__ == "__main__":
    for i, s in enumerate(samples):
        print(f"Iteration {i}: {s}")
    assert len(samples) == 4
