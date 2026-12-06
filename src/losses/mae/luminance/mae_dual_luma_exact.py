import cupy as cp

_LUMA_W = cp.array([0.2126, 0.7152, 0.0722], dtype=cp.float32)
_SHADOW_W = cp.array([0.3937, 0.1424, 0.4639], dtype=cp.float32)

# Per-channel Euclidean combination of Luma and Shadow multipliers
_CHANNEL_W = cp.sqrt(_LUMA_W * _LUMA_W + _SHADOW_W * _SHADOW_W)
_NORM_SCALE = cp.float32(1.0) / cp.sqrt(cp.sum(_CHANNEL_W * _CHANNEL_W))

def mae_dual_luma_exact(target, pred, derivative=False, axis=None):
	"""
	Per-channel Luma + Shadow loss.
	Applies Luma and Shadow multipliers directly to each R, G, B channel
	and combines them per channel—zero extra vectors, 100% RGB exact.
	"""
	if target.ndim == 1:
		target = target[None, :]
	if pred.ndim == 1:
		pred = pred[None, :]

	pred = pred.astype(cp.float32, copy=False)
	target = target.astype(cp.float32, copy=False)
	eps = cp.float32(1e-8)

	# Weight each channel by its combined Luma + Shadow multiplier
	weighted_diff = (pred - target) * _CHANNEL_W
	mag = cp.sqrt(cp.sum(weighted_diff * weighted_diff, axis=-1) + eps) * _NORM_SCALE

	if derivative:
		inv_n = cp.float32(1.0) / cp.float32(mag.size)
		denom = (mag / _NORM_SCALE) + eps
		return (inv_n * _NORM_SCALE) * (weighted_diff * _CHANNEL_W) / denom[..., None]

	reduce_axis = axis[:-1] if isinstance(axis, tuple) else axis
	return cp.mean(mag, axis=reduce_axis, dtype=cp.float32)
