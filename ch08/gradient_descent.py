import jax
import jax.numpy as jnp

def loss_fn(params, x, y):
    w, b = params
    return jnp.mean((w * x + b - y) ** 2)

if __name__ == "__main__":
    x = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = 2.5 * x + 1.0
    params = (0.0, 0.0)
    lr = 0.01
    grad_fn = jax.value_and_grad(loss_fn)
    for step in range(200):
        loss, grads = grad_fn(params, x, y)
        params = (params[0] - lr * grads[0], params[1] - lr * grads[1])
        if step % 50 == 0:
            print(f"Step {step:3d}: loss={loss:.4f} w={params[0]:.3f} b={params[1]:.3f}")
    print(f"Final: w={params[0]:.3f} (target 2.5), b={params[1]:.3f} (target 1.0)")
