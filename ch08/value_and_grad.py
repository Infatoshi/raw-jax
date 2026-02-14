import jax
import jax.numpy as jnp

def mse(w, x, y):
    return jnp.mean((w * x - y) ** 2)

if __name__ == "__main__":
    x = jnp.array([1.0, 2.0, 3.0, 4.0])
    y = jnp.array([2.0, 4.0, 6.0, 8.0])
    loss, grad = jax.value_and_grad(mse)(1.5, x, y)
    print(f"loss = {loss:.4f}")
    print(f"grad = {grad:.4f}")
