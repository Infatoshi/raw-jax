import jax.numpy as jnp

nchw = jnp.arange(2 * 3 * 4 * 4).reshape(2, 3, 4, 4)
nhwc = jnp.transpose(nchw, (0, 2, 3, 1))
back = jnp.transpose(nhwc, (0, 3, 1, 2))

if __name__ == "__main__":
    print(f"NCHW: {nchw.shape}")
    print(f"NHWC: {nhwc.shape}")
    print(f"Back: {back.shape}")
    assert nhwc.shape == (2, 4, 4, 3)
    assert jnp.allclose(nchw, back)
