import cupy as cp

_LUMA_W = cp.array([0.2126, 0.7152, 0.0722], dtype=cp.float32)


def mse_luma(target, pred, derivative=False, axis=None):
	"""Mean Squared Error on Rec. 709 luminance channel, with optional derivative."""
	pred = pred.astype(cp.float32, copy=False)
	target = target.astype(cp.float32, copy=False)

	diff = (pred - target) @ _LUMA_W

	if derivative:
		inv_n = cp.float32(2.0 / diff.size)
		d_luma = diff * inv_n
		return d_luma[..., None] * _LUMA_W

	reduce_axis = axis[:-1] if isinstance(axis, tuple) else axis
	return cp.mean(diff * diff, axis=reduce_axis, dtype=cp.float32)
