import jax
import jax.numpy as jnp

def f(x):
    return x ** 2

def g(x):
    return jnp.sin(x) * jnp.exp(-x)

if __name__ == "__main__":
    grad_f = jax.grad(f)
    print(f"f(x) = x^2, f'(3.0) = {grad_f(3.0)}")
    assert jnp.allclose(grad_f(3.0), 6.0)
    grad_g = jax.grad(g)
    print(f"g(x) = sin(x)*exp(-x), g'(1.0) = {grad_g(1.0):.6f}")
