import jax
import jax.numpy as jnp

def vector_fn(x):
    return jnp.array([x[0] ** 2, x[0] * x[1], jnp.sin(x[1])])

def scalar_fn(x):
    return x[0] ** 3 + x[1] ** 2 * x[0]

if __name__ == "__main__":
    x = jnp.array([1.0, 2.0])
    J = jax.jacobian(vector_fn)(x)
    H = jax.hessian(scalar_fn)(x)
    print(f"Jacobian (3x2):\n{J}")
    print(f"Hessian (2x2):\n{H}")
    assert J.shape == (3, 2)
    assert H.shape == (2, 2)
