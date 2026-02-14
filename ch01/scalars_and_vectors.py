import jax.numpy as jnp

scalar = jnp.float32(3.14)
vector = jnp.array([1.0, 2.0, 3.0, 4.0])
matrix = jnp.array([[1, 2, 3], [4, 5, 6]])
tensor = jnp.arange(24).reshape(2, 3, 4)

if __name__ == "__main__":
    print(f"scalar: {scalar}  shape={scalar.shape}  dtype={scalar.dtype}")
    print(f"vector: {vector}  shape={vector.shape}")
    print(f"matrix:\n{matrix}  shape={matrix.shape}")
    print(f"tensor shape={tensor.shape}  ndim={tensor.ndim}  size={tensor.size}")
    assert scalar.shape == ()
    assert vector.shape == (4,)
    assert matrix.shape == (2, 3)
    assert tensor.shape == (2, 3, 4)
