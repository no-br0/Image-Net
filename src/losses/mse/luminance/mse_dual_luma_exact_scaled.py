import cupy as cp

_LUMA_W = cp.array([0.2126, 0.7152, 0.0722], dtype=cp.float32)
_SHADOW_W = cp.array([0.3937, 0.1424, 0.4639], dtype=cp.float32)

_CHANNEL_W2 = (_LUMA_W * _LUMA_W) + (_SHADOW_W * _SHADOW_W)
_NORM_SCALE2 = cp.float32(1.0) / cp.sum(_CHANNEL_W2)

def mse_dual_luma_exact_scaled(target, pred, derivative=False, axis=None):
	"""
	Per-channel Luma + Shadow squared error loss divided by max_range (255.0).
	Matches mse_scaled units (0-255) for direct blending with L1 losses.
	"""
	if target.ndim == 1:
		target = target[None, :]
	if pred.ndim == 1:
		pred = pred[None, :]

	pred = pred.astype(cp.float32, copy=False)
	target = target.astype(cp.float32, copy=False)
	max_range = cp.float32(255.0)

	diff = pred - target
	weighted_sq = (diff * diff) * (_CHANNEL_W2 * _NORM_SCALE2)
	pixel_sq_err = cp.sum(weighted_sq, axis=-1)

	if derivative:
		scale = cp.float32(2.0) / (max_range * cp.float32(pixel_sq_err.size))
		return (scale * _CHANNEL_W2 * _NORM_SCALE2) * diff

	reduce_axis = axis[:-1] if isinstance(axis, tuple) else axis
	return cp.mean(pixel_sq_err, axis=reduce_axis, dtype=cp.float32) / max_range
