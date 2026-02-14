import jax
import jax.numpy as jnp

def loss(w, x, y):
    return jnp.sum((jnp.dot(w, x) - y) ** 2)

per_example_grad = jax.vmap(jax.grad(loss), in_axes=(None, 0, 0))

if __name__ == "__main__":
    w = jax.random.normal(jax.random.key(0), (3,))
    x_batch = jax.random.normal(jax.random.key(1), (8, 3))
    y_batch = jax.random.normal(jax.random.key(2), (8,))
    grads = per_example_grad(w, x_batch, y_batch)
    print(f"Per-example gradients: {grads.shape}")
    print(f"Mean gradient: {jnp.mean(grads, axis=0)}")
    assert grads.shape == (8, 3)
