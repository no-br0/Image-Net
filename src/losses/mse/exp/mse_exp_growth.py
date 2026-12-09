import cupy as cp


def mse_exp_growth(target, pred, derivative=False, axis=None):
	"""
	255 * ((exp(growth_rate * (diff / 255)^2) - 1) / (exp(growth_rate) - 1)):
	Near-zero gradient on fine noise; extreme quadratic-exponential pull on large errors.
	"""
	max_range = cp.float32(255.0)
	growth_rate = cp.float32(3.0)

	diff = pred - target
	norm_sq = (diff * diff) / (max_range * max_range)
	norm_factor = cp.exp(growth_rate) - cp.float32(1.0)
	growth = cp.exp(growth_rate * norm_sq)

	if derivative:
		scale = (cp.float32(2.0) * growth_rate) / (max_range * norm_factor * cp.float32(pred.size))
		grad = scale * growth * diff
		return grad.reshape(pred.shape)

	return cp.mean(max_range * ((growth - cp.float32(1.0)) / norm_factor), axis=axis, dtype=cp.float32)