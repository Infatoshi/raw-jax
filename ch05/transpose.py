import jax.numpy as jnp

mat = jnp.array([[1, 2, 3], [4, 5, 6]])
transposed = mat.T

t = jnp.arange(24).reshape(2, 3, 4)
permuted = jnp.transpose(t, (0, 2, 1))

if __name__ == "__main__":
    print(f"Original (2,3):\n{mat}")
    print(f"Transposed (3,2):\n{transposed}")
    print(f"3D permute (2,3,4) -> {permuted.shape}")
    assert transposed.shape == (3, 2)
    assert permuted.shape == (2, 4, 3)
