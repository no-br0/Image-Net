import cupy as cp

_SHADOW_W = cp.array([0.3937, 0.1424, 0.4639], dtype=cp.float32)


def mae_shadow(target, pred, derivative=False, axis=None):
	"""Mean Absolute Error on shadow-weighted luminance channel, with optional derivative."""
	pred = pred.astype(cp.float32, copy=False)
	target = target.astype(cp.float32, copy=False)

	diff = (pred - target) @ _SHADOW_W

	if derivative:
		inv_n = cp.float32(1.0 / diff.size)
		d_shadow = cp.sign(diff) * inv_n
		return d_shadow[..., None] * _SHADOW_W

	reduce_axis = axis[:-1] if isinstance(axis, tuple) else axis
	return cp.mean(cp.abs(diff), axis=reduce_axis, dtype=cp.float32) * cp.float32(1.0 / 3.0)
