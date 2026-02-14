import jax
import jax.numpy as jnp

def init_params(key):
    k1, k2 = jax.random.split(key)
    return {'w': jax.random.normal(k1, (3, 2)), 'b': jax.random.normal(k2, (2,))}

def forward(params, x):
    return x @ params['w'] + params['b']

if __name__ == "__main__":
    params = init_params(jax.random.key(42))
    x = jnp.ones((4, 3))
    out = forward(params, x)
    print(f"w shape: {params['w'].shape}")
    print(f"b shape: {params['b'].shape}")
    print(f"output shape: {out.shape}")
    assert out.shape == (4, 2)
