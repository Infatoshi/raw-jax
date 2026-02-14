import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

BLOCK = 128

def fma_kernel(a_ref, b_ref, c_ref, o_ref):
    o_ref[...] = a_ref[...] * b_ref[...] + c_ref[...]

def pallas_fma(a, b, c):
    return pl.pallas_call(
        fma_kernel,
        out_shape=jax.ShapeDtypeStruct(a.shape, a.dtype),
        in_specs=[pl.BlockSpec((BLOCK,), lambda i: (i,)),
                  pl.BlockSpec((BLOCK,), lambda i: (i,)),
                  pl.BlockSpec((BLOCK,), lambda i: (i,))],
        out_specs=pl.BlockSpec((BLOCK,), lambda i: (i,)),
        grid=(a.shape[0] // BLOCK,),
        interpret=True,
    )(a, b, c)

if __name__ == "__main__":
    a = jax.random.normal(jax.random.key(0), (1024,))
    b = jax.random.normal(jax.random.key(1), (1024,))
    c = jax.random.normal(jax.random.key(2), (1024,))
    result = pallas_fma(a, b, c)
    expected = a * b + c
    print(f"Pallas FMA: match={jnp.allclose(result, expected)}")
    assert jnp.allclose(result, expected)
