import jax.numpy as jnp

x = jnp.array([1, 2, 3, 4, 5])
set_result = x.at[2].set(99)
add_result = x.at[0].add(100)
slice_result = x.at[1:4].set(0)

mat = jnp.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
row_zeroed = mat.at[0, :].set(0)

if __name__ == "__main__":
    print(f"x.at[2].set(99): {set_result}")
    print(f"x.at[0].add(100): {add_result}")
    print(f"x.at[1:4].set(0): {slice_result}")
    print(f"mat.at[0,:].set(0):\n{row_zeroed}")
    assert set_result[2] == 99
    assert add_result[0] == 101
    assert int(slice_result[2]) == 0
