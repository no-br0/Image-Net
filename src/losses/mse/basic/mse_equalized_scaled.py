import cupy as cp


def mse_equalized_scaled(target, pred, derivative=False, axis=None):
	"""
	Mean Squared Error with equal weighting across luma and RGB, scaled to.
	"""
	if target.ndim == 1:
		target = target[None, :]
	if pred.ndim == 1:
		pred = pred[None, :]

	max_range = cp.float32(255.0)
	w = cp.float32(0.25)

	def transform(rgb):
		l = cp.mean(rgb, axis=-1) * w
		r = rgb[..., 0] * w
		g = rgb[..., 1] * w
		b = rgb[..., 2] * w
		return cp.stack([l, r, g, b], axis=-1)

	tt = transform(target)
	tp = transform(pred)
	r = tp - tt

	if derivative:
		inv_n = cp.float32(2.0) / (max_range * cp.float32(pred.shape[0]))
		grad_t = inv_n * r
		luma_term = cp.float32(0.25 / 3.0) * grad_t[..., 0]

		grad = cp.empty_like(pred)
		grad[..., 0] = luma_term + w * grad_t[..., 1]
		grad[..., 1] = luma_term + w * grad_t[..., 2]
		grad[..., 2] = luma_term + w * grad_t[..., 3]
		return grad

	sq_err = cp.sum(r * r, axis=-1)
	reduce_axis = axis[:-1] if isinstance(axis, tuple) else axis
	return cp.mean(sq_err, axis=reduce_axis, dtype=cp.float32) / max_range
