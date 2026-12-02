import cupy as cp


def mae_equalized(target, pred, derivative=False, axis=None):
	"""
	Mean Absolute Error with equal weighting across luma and RGB.
	- All weights: 0.25
	- Works on both 2D (N, 3) training batches and 3D (G, group_size, 3) group tensors
	- Pure float32 fast path
	"""
	if target.ndim == 1:
		target = target[None, :]
	if pred.ndim == 1:
		pred = pred[None, :]

	pred = pred.astype(cp.float32, copy=False)
	target = target.astype(cp.float32, copy=False)
	eps = cp.float32(1e-8)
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
	mag = cp.sqrt(cp.sum(r * r, axis=-1) + eps)

	if derivative:
		batch_size = cp.float32(pred.shape[0])
		grad_t = (cp.float32(1.0) / batch_size) * (r / (mag[..., None] + eps))
		luma_term = cp.float32(0.25 / 3.0) * grad_t[..., 0]

		grad = cp.empty_like(pred)
		grad[..., 0] = luma_term + w * grad_t[..., 1]
		grad[..., 1] = luma_term + w * grad_t[..., 2]
		grad[..., 2] = luma_term + w * grad_t[..., 3]
		return grad

	# Channel axis (-1) was already collapsed into `mag`, so strip the last axis if tuple
	reduce_axis = axis[:-1] if isinstance(axis, tuple) else axis
	return cp.mean(mag, axis=reduce_axis, dtype=cp.float32)
