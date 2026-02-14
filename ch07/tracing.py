import jax
import jax.numpy as jnp

def my_fn(x):
    print(f"  TRACING: x is {type(x).__name__}")
    return x * 2 + 1

jitted = jax.jit(my_fn)

if __name__ == "__main__":
    print("Call 1 (triggers trace):")
    r1 = jitted(jnp.array(5.0))
    print(f"  Result: {r1}")
    print("Call 2 (cached, no trace):")
    r2 = jitted(jnp.array(10.0))
    print(f"  Result: {r2}")
    print("Call 3 (new shape, retrace):")
    r3 = jitted(jnp.array([1.0, 2.0]))
    print(f"  Result: {r3}")
