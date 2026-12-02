import cupy as cp


def mse(target, pred, derivative=False, axis=None):
	if derivative:
		return (2 * (pred - target) / pred.size).reshape(pred.shape)
	return cp.mean((pred - target) ** 2, axis=axis, dtype=cp.float32)
