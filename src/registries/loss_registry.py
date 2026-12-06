# losses.py

import cupy as cp
import os
from config.config import ENABLE_ADAPTIVE_LOSS_WEIGHTING, LOSS_CONFIG, LOSS_WEIGHTING_POWER_SCALE
from src.losses import *



def select_top_n_loss_groups(target, pred, group_size, top_n=1, bottom_n=0):
	"""
	Evaluates all groups of `group_size` in parallel on the GPU directly via
	LOSS_REGISTRY (using `axis=reduce_axes`) and returns sample indices for
	the `top_n` highest-loss groups and `bottom_n` lowest-loss anchor groups.
	"""
	n_samples = pred.shape[0]
	full_groups = n_samples // group_size
	remainder = n_samples % group_size

	if full_groups == 0:
		return cp.arange(n_samples, dtype=cp.int32), 0.0

	# Zero-copy reshape on GPU into (num_groups, group_size, ...)
	t_full = target[:full_groups * group_size].reshape(full_groups, group_size, *target.shape[1:])
	p_full = pred[:full_groups * group_size].reshape(full_groups, group_size, *pred.shape[1:])
	reduce_axes = tuple(range(1, p_full.ndim))

	raw_group_vals = []
	for loss_name, default_weight in LOSS_CONFIG:
		loss_fn = LOSS_REGISTRY[loss_name]
		# Single vectorised GPU pass across all 13,107 groups at once
		g_vals = loss_fn(t_full, p_full, derivative=False, axis=reduce_axes)

		if remainder > 0:
			rem_val = cp.asarray(
				loss_fn(target[full_groups * group_size:], pred[full_groups * group_size:], derivative=False),
				dtype=cp.float32,
			).reshape(1)
			g_vals = cp.concatenate([g_vals, rem_val])

		raw_group_vals.append((default_weight, g_vals))

	# Exact weighting (static or adaptive) across all groups in parallel on GPU
	stacked_vals = cp.stack([v for _, v in raw_group_vals], axis=0)

	if ENABLE_ADAPTIVE_LOSS_WEIGHTING:
		eps = cp.float32(1e-8)
		weights = cp.power(cp.log(stacked_vals + cp.float32(1.0) + eps), LOSS_WEIGHTING_POWER_SCALE)
		weights = weights / cp.sum(weights, axis=0, keepdims=True)
	else:
		w_vec = cp.array([w for w, _ in raw_group_vals], dtype=cp.float32)[:, None]
		weights = w_vec / cp.sum(w_vec)

	total_group_losses = cp.sum(weights * stacked_vals, axis=0)
	raw_group_totals = cp.sum(stacked_vals, axis=0)
	total_groups = total_group_losses.shape[0]

	group_sizes = cp.full((full_groups,), group_size, dtype=cp.float32)
	if remainder > 0:
		group_sizes = cp.concatenate([group_sizes, cp.array([remainder], dtype=cp.float32)])
	size_weights = group_sizes / cp.sum(group_sizes)

	full_total_raw_loss = float(cp.sum(raw_group_totals * size_weights))

	top_k = max(0, min(int(top_n), total_groups))
	bot_k = max(0, min(int(bottom_n), total_groups - top_k))

	if top_k == 1 and bot_k == 0:
		best_idx = int(cp.argmax(total_group_losses))
		best_start = best_idx * group_size
		best_end = min(best_start + group_size, n_samples)
		return slice(best_start, best_end), full_total_raw_loss

	selected_parts = []
	if top_k > 0:
		selected_parts.append(cp.argpartition(total_group_losses, -top_k)[-top_k:].astype(cp.int32))
	if bot_k > 0:
		selected_parts.append(cp.argpartition(total_group_losses, bot_k)[:bot_k].astype(cp.int32))

	selected_groups = selected_parts[0] if len(selected_parts) == 1 else cp.concatenate(selected_parts)

	offsets = cp.arange(group_size, dtype=cp.int32)
	sel_idx = (selected_groups[:, None] * group_size + offsets[None, :]).ravel()

	if remainder > 0:
		sel_idx = sel_idx[sel_idx < n_samples]

	return sel_idx, full_total_raw_loss








# ==============================
# Combined loss and registry
# ==============================


def combined_loss(target, pred, derivative=False, axis=None):
	if derivative:
		if ENABLE_ADAPTIVE_LOSS_WEIGHTING:
			eps = cp.float32(1e-8)
			raw_vals_gpu = cp.stack([
				loss_fn(target, pred, derivative=False, axis=None)
				for loss_name, _ in LOSS_CONFIG
				for loss_fn in (LOSS_REGISTRY[loss_name],)
			])
			weights = cp.power(cp.log(raw_vals_gpu + cp.float32(1.0) + eps), LOSS_WEIGHTING_POWER_SCALE)
			weights /= cp.sum(weights)
		else:
			w_arr = cp.array([w for _, w in LOSS_CONFIG], dtype=cp.float32)
			weights = w_arr / cp.sum(w_arr)

		total_grad = None
		for i, (loss_name, _) in enumerate(LOSS_CONFIG):
			grad_val = LOSS_REGISTRY[loss_name](target, pred, derivative=True)
			if total_grad is None:
				total_grad = grad_val * weights[i]
			else:
				total_grad += grad_val * weights[i]

		return total_grad


	# Forward: compute losses (scalar when axis=None, 1D GPU array when axis is set)
	raw_vals = []
	for loss_name, default_weight in LOSS_CONFIG:
		loss_fn = LOSS_REGISTRY[loss_name]
		val = loss_fn(target, pred, derivative=False, axis=axis)
		if axis is None:
			raw_vals.append((loss_name, default_weight, float(val)))
		else:
			raw_vals.append((loss_name, default_weight, cp.asarray(val, dtype=cp.float32)))

	# Vectorised path for group ranking (axis is not None)
	if axis is not None:
		stacked_vals = cp.stack([v for _, _, v in raw_vals], axis=0)  # (num_losses, num_groups)

		if ENABLE_ADAPTIVE_LOSS_WEIGHTING:
			eps = cp.float32(1e-8)
			weights = cp.power(cp.log(stacked_vals + cp.float32(1.0) + eps), LOSS_WEIGHTING_POWER_SCALE)
			weights = weights / cp.sum(weights, axis=0, keepdims=True)
		else:
			w_vec = cp.array([w for _, w, _ in raw_vals], dtype=cp.float32)[:, None]
			weights = w_vec / cp.sum(w_vec)

		weighted_vals = weights * stacked_vals
		total_vec = cp.sum(weighted_vals, axis=0)
		breakdown = {name: weighted_vals[i] for i, (name, _, _) in enumerate(raw_vals)}
		raw_loss = {name: stacked_vals[i] for i, (name, _, _) in enumerate(raw_vals)}
		return total_vec, breakdown, raw_loss

	# Original scalar path (axis is None)
	if ENABLE_ADAPTIVE_LOSS_WEIGHTING:
		eps = 1e-8
		weights = [
			float(cp.power(cp.log(val_scalar + 1.0 + eps), LOSS_WEIGHTING_POWER_SCALE))
			for _, _, val_scalar in raw_vals
		]
	else:
		weights = [w for _, w, _ in raw_vals]

	weights = cp.array(weights, dtype=cp.float32)
	weights /= weights.sum()
	weights = weights.tolist()

	total_scalar = 0.0
	breakdown = {}
	raw_loss = {}

	for (loss_name, _, val_scalar), w in zip(raw_vals, weights):
		weighted = w * val_scalar
		total_scalar += weighted
		breakdown[loss_name] = weighted
		raw_loss[loss_name] = val_scalar

	return total_scalar, breakdown, raw_loss


def wrapped_combined_loss(y_true, y_pred, derivative=False, axis=None):
	if derivative:
		return combined_loss(y_true, y_pred, derivative=True)
	total, _, _ = combined_loss(y_true, y_pred, derivative=False, axis=axis)
	return total



LOSS_REGISTRY = {
	"combined": combined_loss,
	"wrapped_combined": wrapped_combined_loss,

	"maxe": maxe,
	"mae": mae,
	"mae_luma": mae_luma,
	"mae_shadow": mae_shadow,
	"mae_equalized": mae_equalized,
	"mae_dual_luma": mae_dual_luma,
	"mae_dual_luma_exact": mae_dual_luma_exact,
	
	"mse": mse,
	"mse_luma": mse_luma,
	"mse_luma_scaled": mse_luma_scaled,
	"mse_shadow": mse_shadow,
	"mse_shadow_scaled": mse_shadow_scaled,
	"mse_equalized": mse_equalized,
	"mse_equalized_scaled": mse_equalized_scaled,
	"maxse": maxse,
	"maxse_scaled": maxse_scaled,
	"mse_dual_luma": mse_dual_luma,
	"mse_dual_luma_scaled": mse_dual_luma_scaled,
	"mse_dual_luma_exact": mse_dual_luma_exact,
	"mse_dual_luma_exact_scaled": mse_dual_luma_exact_scaled,

	"exp_decay": exp_decay,
	"exp_growth": exp_growth,
	"mse_scaled": mse_scaled,
	"exp_decay_5": exp_decay_5,
}
