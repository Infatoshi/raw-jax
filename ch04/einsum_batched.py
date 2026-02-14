import jax.numpy as jnp

batch = 4
Q = jnp.ones((batch, 8, 16))
K = jnp.ones((batch, 8, 16))
scores = jnp.einsum('bsd,btd->bst', Q, K)

A_batch = jnp.ones((batch, 3, 4))
B_batch = jnp.ones((batch, 4, 2))
batched_mm = jnp.einsum('bij,bjk->bik', A_batch, B_batch)

if __name__ == "__main__":
    print(f"Attention scores: Q{Q.shape} x K{K.shape} -> {scores.shape}")
    print(f"Batched matmul: {A_batch.shape} x {B_batch.shape} -> {batched_mm.shape}")
    assert scores.shape == (4, 8, 8)
    assert batched_mm.shape == (4, 3, 2)
