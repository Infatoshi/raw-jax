import jax
import jax.numpy as jnp

def predict(w, x):
    return jnp.dot(w, x)

batched_predict = jax.vmap(predict, in_axes=(None, 0))

if __name__ == "__main__":
    w = jax.random.normal(jax.random.key(0), (3, 4))
    x_batch = jax.random.normal(jax.random.key(1), (8, 4))
    result = batched_predict(w, x_batch)
    print(f"Single: w{w.shape} @ x{x_batch[0].shape} = {predict(w, x_batch[0]).shape}")
    print(f"Batched: {result.shape}")
    assert result.shape == (8, 3)
