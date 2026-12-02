import cupy as cp


def exp_growth(target, pred, derivative=False, axis=None):
	"""
	exp(growth_rate * diff) - 1: Gentle gradient near zero; ramps up smoothly on large errors.
	"""
	max_range = cp.float32(255.0)
	growth_rate = cp.float32(3.0)
	eps = cp.float32(1e-6)

	diff = pred - target
	abs_diff = cp.sqrt(diff * diff + eps)
	scale = growth_rate / max_range
	norm_factor = cp.exp(growth_rate) - cp.float32(1.0)
	growth = cp.exp(scale * abs_diff)

	if derivative:
		grad = ((growth_rate * growth / norm_factor) * (diff / abs_diff)) / cp.float32(pred.size)
		return grad.reshape(pred.shape)

	return cp.mean(max_range * ((growth - 1.0) / norm_factor), axis=axis, dtype=cp.float32)