import cupy as cp

def mae(target, pred, derivative=False, axis=None):
	if derivative:
		return cp.sign(pred - target) / pred.size
	return cp.mean(cp.abs(pred - target), axis=axis, dtype=cp.float32)