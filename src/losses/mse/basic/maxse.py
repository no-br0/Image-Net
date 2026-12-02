import cupy as cp


def maxse(target, pred, derivative=False, axis=None):
	"""
	Maximum Squared Error (worst single element squared error across batch or group).
	"""
	diff = pred - target
	sq_diff = diff * diff

	if derivative:
		k = cp.argmax(sq_diff)
		grad = cp.zeros(pred.size, dtype=cp.float32)
		grad[k] = cp.float32(2.0) * diff.ravel()[k]
		return grad.reshape(pred.shape)

	return cp.max(sq_diff, axis=axis)
