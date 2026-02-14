import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

BLOCK = 128

def add_kernel(x_ref, y_ref, o_ref):
    o_ref[...] = x_ref[...] + y_ref[...]

def pallas_add(x, y):
    return pl.pallas_call(
        add_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        in_specs=[pl.BlockSpec((BLOCK,), lambda i: (i,)),
                  pl.BlockSpec((BLOCK,), lambda i: (i,))],
        out_specs=pl.BlockSpec((BLOCK,), lambda i: (i,)),
        grid=(x.shape[0] // BLOCK,),
        interpret=True,
    )(x, y)

if __name__ == "__main__":
    x = jax.random.normal(jax.random.key(0), (1024,))
    y = jax.random.normal(jax.random.key(1), (1024,))
    result = pallas_add(x, y)
    expected = x + y
    print(f"Pallas add: match={jnp.allclose(result, expected)}")
    assert jnp.allclose(result, expected)
