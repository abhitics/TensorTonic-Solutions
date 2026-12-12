import numpy as np

def batch_norm_forward(x: list, gamma: list, beta: list, eps: float = 1e-5) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    x_arr = np.asarray(x, dtype=float)
    gamma_arr = np.asarray(gamma, dtype=float)
    beta_arr = np.asarray(beta, dtype=float)

    if x_arr.ndim == 2:
        axes = (0,)
        param_shape = (1, -1)
    elif x_arr.ndim == 4:
        axes = (0, 2, 3)
        param_shape = (1, -1, 1, 1)
    else:
        pass

    batch_mean = np.mean(x_arr, axis=axes, keepdims=True)
    batch_var = np.mean((x_arr - batch_mean) ** 2, axis=axes, keepdims=True)

    x_cap = (x_arr - batch_mean) / np.sqrt(batch_var + eps)


    gamma_b = gamma_arr.reshape(param_shape)
    beta_b = beta_arr.reshape(param_shape)
    return gamma_b * x_cap + beta_b
