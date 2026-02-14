import jax
import jax.numpy as jnp

def init_mlp(key, sizes):
    params = []
    for i in range(len(sizes) - 1):
        key, k = jax.random.split(key)
        w = jax.random.normal(k, (sizes[i], sizes[i+1])) * jnp.sqrt(2.0 / sizes[i])
        b = jnp.zeros(sizes[i+1])
        params.append({'w': w, 'b': b})
    return params

def forward(params, x):
    for layer in params[:-1]:
        x = jax.nn.relu(x @ layer['w'] + layer['b'])
    return x @ params[-1]['w'] + params[-1]['b']

if __name__ == "__main__":
    params = init_mlp(jax.random.key(42), [2, 32, 32, 1])
    x = jnp.array([[1.0, 2.0]])
    out = forward(params, x)
    print(f"MLP [2, 32, 32, 1]: input {x.shape} -> output {out.shape}")
    assert out.shape == (1, 1)
