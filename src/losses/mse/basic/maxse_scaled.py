import cupy as cp


def maxse_scaled(target, pred, derivative=False, axis=None):
	"""
	Scaled Maximum Squared Error (divided by 255.0 so range and gradient stay proportional to [0, 255]).
	"""
	max_range = cp.float32(255.0)
	diff = pred - target
	sq_diff = diff * diff

	if derivative:
		k = cp.argmax(sq_diff)
		grad = cp.zeros(pred.size, dtype=cp.float32)
		grad[k] = (cp.float32(2.0) * diff.ravel()[k]) / max_range
		return grad.reshape(pred.shape)

	return cp.max(sq_diff, axis=axis) / max_range
