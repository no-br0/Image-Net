import cupy as cp


def maxe(target, pred, derivative=False, axis=None):
	pred = pred.astype(cp.float32, copy=False)
	target = target.astype(cp.float32, copy=False)
	diff = pred - target
	abs_diff = cp.abs(diff)

	if derivative:
		k = cp.argmax(abs_diff)
		grad = cp.zeros(pred.size, dtype=cp.float32)
		grad[k] = cp.sign(diff.ravel()[k])
		return grad.reshape(pred.shape)

	return cp.max(abs_diff, axis=axis)
