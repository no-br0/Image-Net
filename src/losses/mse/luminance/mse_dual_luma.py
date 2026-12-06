import cupy as cp

_LUMA_W = cp.array([0.2126, 0.7152, 0.0722], dtype=cp.float32)
_SHADOW_W = cp.array([0.3937, 0.1424, 0.4639], dtype=cp.float32)
_INV_SQRT2 = cp.float32(0.70710678)


def mse_dual_luma(target, pred, derivative=False, axis=None):
	"""
	Squared 2D Euclidean loss combining Rec. 709 luma and shadow-weighted luma,
	scaled so uniform channel shifts match standard MSE units.
	"""
	if target.ndim == 1:
		target = target[None, :]
	if pred.ndim == 1:
		pred = pred[None, :]

	pred = pred.astype(cp.float32, copy=False)
	target = target.astype(cp.float32, copy=False)

	diff = pred - target
	e_luma = (diff @ _LUMA_W) * _INV_SQRT2
	e_shad = (diff @ _SHADOW_W) * _INV_SQRT2

	sq_err = e_luma * e_luma + e_shad * e_shad

	if derivative:
		inv_n = cp.float32(2.0) / cp.float32(sq_err.size)
		g_luma = inv_n * e_luma * _INV_SQRT2
		g_shad = inv_n * e_shad * _INV_SQRT2

		return g_luma[..., None] * _LUMA_W + g_shad[..., None] * _SHADOW_W

	reduce_axis = axis[:-1] if isinstance(axis, tuple) else axis
	return cp.mean(sq_err, axis=reduce_axis, dtype=cp.float32)
