import jax
import jax.numpy as jnp
import time

def slow_fn(x):
    for _ in range(5):
        x = x @ x.T
        x = jnp.tanh(x)
    return x

fast_fn = jax.jit(slow_fn)

if __name__ == "__main__":
    x = jax.random.normal(jax.random.key(0), (256, 256))
    _ = fast_fn(x).block_until_ready()
    start = time.perf_counter()
    for _ in range(10):
        _ = slow_fn(x).block_until_ready()
    no_jit = (time.perf_counter() - start) / 10
    start = time.perf_counter()
    for _ in range(10):
        _ = fast_fn(x).block_until_ready()
    with_jit = (time.perf_counter() - start) / 10
    print(f"Without JIT: {no_jit*1000:.2f} ms")
    print(f"With JIT:    {with_jit*1000:.2f} ms")
    print(f"Speedup:     {no_jit/with_jit:.0f}x")
    assert no_jit > with_jit
