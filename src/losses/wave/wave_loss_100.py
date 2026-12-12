import cupy as cp

def wave_loss_100(target, pred, derivative=False, axis=None):
	segment = cp.float32(100.0)
	k = cp.float32(2.0 * cp.pi) / segment
	amp = segment * cp.float32(0.5)
	
	diff = pred - target
	
	if derivative:
		return (amp * k * cp.sin(k * diff)) / pred.size
		
	loss = amp * (cp.float32(1.0) - cp.cos(k * diff))
	return cp.mean(loss, axis=axis, dtype=cp.float32)
