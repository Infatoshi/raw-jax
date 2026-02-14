import jax.numpy as jnp

x = jnp.arange(12)
as_3x4 = x.reshape(3, 4)
as_2x2x3 = x.reshape(2, 2, 3)
inferred = x.reshape(6, -1)

if __name__ == "__main__":
    print(f"Original: {x}  shape={x.shape}")
    print(f"reshape(3, 4):\n{as_3x4}")
    print(f"reshape(2, 2, 3):\n{as_2x2x3}")
    print(f"reshape(6, -1): shape={inferred.shape}")
    assert as_3x4.shape == (3, 4)
    assert as_2x2x3.shape == (2, 2, 3)
    assert inferred.shape == (6, 2)
