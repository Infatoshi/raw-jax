import jax
import jax.numpy as jnp

def init_mlp(key, sizes):
    params = []
    for i in range(len(sizes) - 1):
        key, k = jax.random.split(key)
        w = jax.random.normal(k, (sizes[i], sizes[i+1])) * jnp.sqrt(2.0 / sizes[i])
        params.append({'w': w, 'b': jnp.zeros(sizes[i+1])})
    return params

def forward(params, x):
    for layer in params[:-1]:
        x = jax.nn.relu(x @ layer['w'] + layer['b'])
    return x @ params[-1]['w'] + params[-1]['b']

def mse_loss(params, x, y):
    return jnp.mean((forward(params, x) - y) ** 2)

@jax.jit
def train_step(params, x, y, lr):
    loss, grads = jax.value_and_grad(mse_loss)(params, x, y)
    return jax.tree.map(lambda p, g: p - lr * g, params, grads), loss

if __name__ == "__main__":
    key = jax.random.key(0)
    k1, k2 = jax.random.split(key)
    params = init_mlp(k1, [2, 64, 64, 1])
    x_train = jax.random.normal(k2, (200, 2))
    y_train = x_train[:, 0:1] ** 2 + x_train[:, 1:2] ** 2
    for step in range(500):
        params, loss = train_step(params, x_train, y_train, 0.001)
        if step % 100 == 0:
            print(f"Step {step}: loss={loss:.4f}")
    print(f"Final loss: {loss:.4f}")
