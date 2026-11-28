# pattern_registry.py
from typing import Dict, List, Tuple
import cupy as cp
from src.inputs import *  # all your @free_after generators
import random
import sys

# Registry of layer names -> generator function
PATTERN_REGISTRY = {
	"perlin": perlin,
	"grid": grid,
	"flow_field": flow_field,
	"heightmap_flow_spectrum": heightmap_flow_spectrum,
	"blue_noise": blue_noise,
	"edge_like_flow": edge_like_flow,
	"multi_scale_flow": multi_scale_flow,
	"procedural_curvature": procedural_curvature,
	"gradient_edges": gradient_edges,
	"synthetic_segmentation": synthetic_segmentation,
	"voronoi_segmentation": voronoi_segmentation,
	"voronoi_cells": voronoi_cells,
	"fractal": fractal,
	"gaussian_noise": gaussian_noise,
	"simplex_noise": simplex_noise,
	"linear_gradient": linear_gradient,
	"radial_gradient": radial_gradient,
	"bilinear_blend": bilinear_blend,
	"random_gradient_field": random_gradient_field,
	"laplacian_gaussian": laplacian_gaussian,
	"random_line_overlay": random_line_overlay,
	"curl_noise_flow": curl_noise_flow,
	"checkerboard": checkerboard,
	"checkerboard_alt_gray": checkerboard_alt_gray,
	"full_random": full_random,
	"fbm_noise": fbm_noise,
	"fbm_vein": fbm_vein,
	"fbm_rock": fbm_rock,
	"triangle_pattern": triangle_pattern,
	"hexagon_pattern": hexagon_pattern,
	"perlin_flow": perlin_flow,
	"bandpass": bandpass,
	"checkerboard_radial": checkerboard_radial,
	"domain_warped_fbm": domain_warped_fbm,
	"wind_warped_blobs": wind_warped_blobs,
	
	"log_polar": log_polar,
	"fm_synth": fm_synth,
	"voronoi_l1": voronoi_l1,
	"worley_ridge": worley_ridge,
	"truchet_maze": truchet_maze,
	"ridged_trig": ridged_trig,
	"xor_fractal": xor_fractal,
	"prime_hash": prime_hash,
	"turing_spots": turing_spots,
	"quasirandom_r2": quasirandom_r2,
	"z_order_curve": z_order_curve,
	"grid_varied": grid_varied,
	"fractal_fast": fractal_fast,
	"fractal_infinite": fractal_infinite,
	"voronoi_segmentation_infinite": voronoi_segmentation_infinite,
	"perlin_infinite": perlin_infinite,
	"grid_varied_infinite": grid_varied_infinite,
	"curl_noise_flow_infinite": curl_noise_flow_infinite,
}


def inject_input_seeds(input_config, target_image_seed:int):
	rng = random.Random(target_image_seed)

	for i in range(len(input_config)):
		input_config[i]["seed"] = rng.randint(1, sys.maxsize)
	
	return input_config

def build_input_stack(
	H: int, 
	W: int, 
	pattern_cfg: List[Dict], 
	quantize_inputs: bool = True,
) -> Tuple[cp.ndarray, List[str]]:
	"""
	Build a stacked (H, W, C) uint8 tensor on GPU from a list of layer configs.
	VRAM‑tight: preallocates entire channel buffer and writes in place.
	"""

	# ---- Pass 1: count total channels, collect names ----
	total_C = 0
	name_template: List[str] = []
	for cfg in pattern_cfg:
		gen_fn = PATTERN_REGISTRY[cfg["type"]]
		# Quick shape‑only dry run: call with cfg but don't keep result
		arr, nm = gen_fn(H, W, dict(cfg))
		total_C += arr.shape[0]
		name_template.extend(nm)
		del arr  # release ASAP

	# ---- Pass 2: allocate output buffer ----
	chan_buf = cp.zeros((total_C, H, W), dtype=cp.float32)
	names: List[str] = []
	idx = 0

	# ---- Pass 3: generate each layer into buffer ----
	for cfg in pattern_cfg:
		gen_fn = PATTERN_REGISTRY[cfg["type"]]
		arr, nm = gen_fn(H, W, cfg)  # arr shape: (C_i, H, W) float32 [0,1]
		cnum = arr.shape[0]
		chan_buf[idx:idx + cnum, :, :] = arr
		names.extend(nm)
		idx += cnum

	# ---- Final: scale to uint8 and reshape ----
	cp.clip(chan_buf, 0.0, 1.0, out=chan_buf)
	chan_buf *= cp.float32(255.0)
	if quantize_inputs:
		X_out = cp.moveaxis(chan_buf.astype(cp.uint8, copy=False), 0, -1)  # (H, W, C)
	else:
		X_out = cp.moveaxis(chan_buf, 0, -1).copy()


	cp.get_default_memory_pool().free_all_blocks()
	return X_out, names
