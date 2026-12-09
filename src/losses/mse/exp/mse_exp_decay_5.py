import cupy as cp


def mse_exp_decay_5(target, pred, derivative=False, axis=None):
	"""
	255 * (1 - exp(-decay_rate * (diff / 255)^2)):
	Smooth zero-slope at exact match, peaks on mid-range errors, ignores extreme outliers.
	"""
	max_range = cp.float32(255.0)
	decay_rate = cp.float32(5.0)

	diff = pred - target
	norm_sq = (diff * diff) / (max_range * max_range)
	closeness = cp.exp(-decay_rate * norm_sq)

	if derivative:
		scale = (cp.float32(2.0) * decay_rate) / (max_range * cp.float32(pred.size))
		grad = scale * closeness * diff
		return grad.reshape(pred.shape)

	return cp.mean(max_range * (cp.float32(1.0) - closeness), axis=axis, dtype=cp.float32)