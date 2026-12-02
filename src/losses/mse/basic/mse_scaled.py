import cupy as cp


def mse_scaled(target, pred, derivative=False, axis=None):
	max_range = 255.0

	if derivative:
		return (2 * (pred - target) / (max_range * cp.float32(pred.size))).reshape(pred.shape)
	return cp.mean((pred - target) ** 2, axis=axis, dtype=cp.float32) / max_range
