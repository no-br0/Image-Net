# worker_train.py
import json
import os

import cupy as cp
from config.config import (
	ENABLE_ROTATE_TARGET_IMAGE, HELDOUT_SEED, MULTI_IMAGE_COUNT,
	ROTATE_TARGET_FREQ, SAVE_INTERVAL, USE_PAIR_COVERAGE_CYCLE,
	)
from src.registries.image_registry import get_image_path, get_registry_size, get_seed
from src.registries.pattern_registry import build_input_stack, inject_input_seeds
from src.data_utils import load_rgb_image, make_neighbor_stream
from src.train import train_streaming
from src.neural_net import NeuralNet
from src.registries.loss_registry import LOSS_REGISTRY
import math, numpy as np
from config.log_dir import SETTINGS_FILE

def build_stream(input_config, model, batch_size):
	images, pixel_offsets, global_indices = build_multi_image_dataset(
		model, input_config
	)

	stream = make_neighbor_stream(
		images,
		pixel_offsets,
		global_indices,
		patch_size=model.patch_size,
		batch_size=batch_size,
	)
	return stream




def get_active_images(global_epoch, reg_size, count):
	step_index = int(global_epoch // ROTATE_TARGET_FREQ)

	if USE_PAIR_COVERAGE_CYCLE:

		total = math.comb(reg_size, count)

		lap = step_index // total
		pos = step_index % total

		# CPU RNG (faster, no GPU sync)
		rng = np.random.default_rng(lap)
		shuffled_index = int(rng.permutation(total)[pos])

		# Combinatorial unranking (O(k))
		r = shuffled_index
		result = []
		x = 0

		for i in range(count):
			for j in range(x, reg_size):
				c = math.comb(reg_size - j - 1, count - i - 1)
				if r < c:
					result.append(j + 1)
					x = j + 1
					break
				r -= c

		return result

	else:
		seed = int(max(0, global_epoch))
		rng = np.random.default_rng(seed)
		perm = rng.permutation(reg_size) + 1
		return perm[:count].tolist()



def build_image_dataset(image_id: int, input_config, patch_size, quantize_inputs):
	cfg = inject_input_seeds(input_config, get_seed(image_id))

	Y_rgb = load_rgb_image(get_image_path(image_id))
	H, W = int(Y_rgb.shape[0]), int(Y_rgb.shape[1])
	pad = patch_size // 2
	H_proc = H + (2 * pad)
	W_proc = W + (2 * pad)

	X_u8, _ = build_input_stack(H_proc, W_proc, cfg, quantize_inputs)

	return {
		"X": X_u8.astype(cp.float32),               # (H_proc, W_proc, Cx)
		"T": Y_rgb.reshape(-1, 3).astype(cp.float32),  # (H*W, 3)
		"H": H,
		"W": W,
		"pad": pad,
	}

	

def build_multi_image_dataset(model, input_config):
	reg_size = get_registry_size()

	if not ENABLE_ROTATE_TARGET_IMAGE:
		if MULTI_IMAGE_COUNT == 1:
			active_ids = [HELDOUT_SEED]
		else:
			active_ids = get_active_images(0, reg_size, MULTI_IMAGE_COUNT)
			print(f" Active Image IDs: {active_ids}")
	else:
		active_ids = get_active_images(
			model.GLOBAL_EPOCH,
			reg_size,
			MULTI_IMAGE_COUNT,
		)
		print(f" Active Image IDs: {active_ids}")

	images = []
	pixel_offsets = []
	total_pixels = 0

	for img_id in active_ids:
		rec = build_image_dataset(img_id, input_config, model.patch_size, model.QUANTIZE_INPUTS)
		n_pix = rec["H"] * rec["W"]
		pixel_offsets.append(total_pixels)
		total_pixels += n_pix
		images.append(rec)

	pixel_offsets = cp.asarray(pixel_offsets, dtype=cp.int64)
	global_indices = cp.arange(total_pixels, dtype=cp.int64)

	return images, pixel_offsets, global_indices



def worker_main(conn, model_state, epochs, batch_size, loss_name, shuffle):
	model = NeuralNet.from_state(model_state)

	stream = build_stream(model.input_config, model, batch_size)

	for i in range(epochs):
		# run exactly ONE epoch
		timing_log = train_streaming(
			model,
			stream=stream,
			batch_size=batch_size,
			shuffle=shuffle,
			error_func=LOSS_REGISTRY[loss_name],
			telemetry_logger=None,
		)

		# send updated model to main
		conn.send(("epoch", {
			"state": model.to_state(),
			"timing": timing_log,	
		}))

		# wait for main to tell us to continue
		try:
			cmd = conn.recv()
			if cmd == "continue":
				model.GLOBAL_EPOCH += 1
			else:
				break
		except EOFError:
			return

		if model.GLOBAL_EPOCH % SAVE_INTERVAL == 0:
			try:
				if os.path.exists(SETTINGS_FILE):
					with open(SETTINGS_FILE) as f:
						settings = json.load(f)
					MODEL_SAVE_PATH = settings.get("MODEL_SAVE_PATH", None)
				else:
					MODEL_SAVE_PATH = None
				
				if MODEL_SAVE_PATH is not None:
					model.save(MODEL_SAVE_PATH)
			except Exception as e:
				print("model: ", model)
				print("MODEL_SAVE_PATH: ", MODEL_SAVE_PATH)
				print(f"Failed to save model: {e}")

		is_last_iteration = (i == epochs - 1)

		if ENABLE_ROTATE_TARGET_IMAGE and not is_last_iteration:
			if model.GLOBAL_EPOCH % ROTATE_TARGET_FREQ == 0:
				stream.delete_data()
				del stream
				cp.get_default_memory_pool().free_all_blocks()
				stream = build_stream(model.input_config, model, batch_size)

		if is_last_iteration:
			stream.delete_data()
			del stream
			cp.get_default_memory_pool().free_all_blocks()


	# final state for this chunk
	conn.send(("done", model.to_state()))
	conn.close()

	cp.cuda.Device().synchronize()
