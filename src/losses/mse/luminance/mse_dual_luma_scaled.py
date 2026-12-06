import cupy as cp

_LUMA_W = cp.array([0.2126, 0.7152, 0.0722], dtype=cp.float32)
_SHADOW_W = cp.array([0.3937, 0.1424, 0.4639], dtype=cp.float32)
_INV_SQRT2 = cp.float32(0.70710678)


def mse_dual_luma_scaled(target, pred, derivative=False, axis=None):
	"""
	Squared 2D Euclidean loss combining Rec. 709 luma and shadow-weighted luma,
	divided by max_range (255.0) to match mse_scaled units (0-255).
	"""
	if target.ndim == 1:
		target = target[None, :]
	if pred.ndim == 1:
		pred = pred[None, :]

	pred = pred.astype(cp.float32, copy=False)
	target = target.astype(cp.float32, copy=False)
	max_range = cp.float32(255.0)

	diff = pred - target
	e_luma = (diff @ _LUMA_W) * _INV_SQRT2
	e_shad = (diff @ _SHADOW_W) * _INV_SQRT2

	sq_err = e_luma * e_luma + e_shad * e_shad

	if derivative:
		scale = cp.float32(2.0) / (max_range * cp.float32(sq_err.size))
		g_luma = scale * e_luma * _INV_SQRT2
		g_shad = scale * e_shad * _INV_SQRT2

		return (g_luma[..., None] * _LUMA_W + g_shad[..., None] * _SHADOW_W).reshape(pred.shape)

	reduce_axis = axis[:-1] if isinstance(axis, tuple) else axis
	return cp.mean(sq_err, axis=reduce_axis, dtype=cp.float32) / max_range
