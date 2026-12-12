# neural_net.py
from src.backend_cupy import to_device, to_cpu, _ACT_MAP
from src.losses import mse
from config.log_dir import SAVE_ERROR_LOG_PATH, INPUT_CONFIG_PATH
# At the top of neural_net.py:
from config.config import (
		ENABLE_SET_LR, LEARNING_RATE, OPTIMISER, 
		ENABLE_GROUP_BATCHING, GROUP_BATCH_SIZE, TOP_N_GROUPS,
		BATCH_SIZE, QUANTIZE_INPUTS, BOTTOM_N_GROUPS,
		LOSS_CONFIG, LOSS_NAME,
)
from src.registries.loss_registry import (
		LOSS_REGISTRY,
		make_combined_loss,
		make_combined_loss_euclidean,
)

import json, os
from src.registries.optimiser_registry import OPTIMISER_REGISTRY
import cupy as cp
import numpy as np

def _act_name(fn):
	for name, f in _ACT_MAP.items():
		if f is fn:
			return name
	return "linear"




class NeuralNet:
	def __init__(self, topology, model_name, patch_size,
				learning_rate=0.0005,
				hidden_activation_function=_ACT_MAP["relu"],
				output_activation_function=_ACT_MAP["linear"],
				grad_clip_norm=1.0, seed=42,
				input_config=None, loss_config=LOSS_CONFIG, loss_name=LOSS_NAME):
		
		self.topology = list(topology)
		self.learning_rate = float(learning_rate)
		self.model_name = model_name
		self.patch_size = patch_size
		
		self.hidden_activation = (
			_ACT_MAP[hidden_activation_function]
			if isinstance(hidden_activation_function, str)
			else hidden_activation_function
		)
		self.output_activation = (
			_ACT_MAP[output_activation_function]
			if isinstance(output_activation_function, str)
			else output_activation_function    
		)

		self.loss_name = str(loss_name)
		self.loss_config = (
			[(str(n), float(w)) for n, w in loss_config]
		)
		self._build_loss_functions()
		
		self.grad_clip_norm = grad_clip_norm
		self.rng = cp.random.RandomState(seed)
		self.seed = seed
		self.batch_index = 0
		
		if input_config is None:
			with open(INPUT_CONFIG_PATH, "r") as f:
				self.input_config = json.load(f)
		else:
			self.input_config = input_config
		
		# Parameters
		self.weights = []
		self.bias = []
		self._init_weights_and_biases()
		self.size = len(self.weights)

		self.activated_output = None
		
		# Forward/backward reusable buffers
		self.netIns = [None] * self.size   # pre-activation Z
		self.netOuts = [None] * self.size  # activation A (input to each layer)
		self.grad_W_buf = [cp.zeros_like(w) for w in self.weights]
		self.grad_b_buf = [cp.zeros_like(b) for b in self.bias]
		self.delta_buf = None  # shaped to current output on first backprop

		
		self.optimiser = OPTIMISER_REGISTRY.get(OPTIMISER.get("name", "sgd"))(OPTIMISER)

		self.current_loss = None
		self.previous_loss = None

		self.GLOBAL_EPOCH:int = 0
		self.ENABLE_GROUP_BATCHING:bool = bool(ENABLE_GROUP_BATCHING)
		self.GROUP_BATCH_SIZE:int = int(GROUP_BATCH_SIZE)
		self.TOP_N_GROUPS = int(TOP_N_GROUPS)
		self.BOTTOM_N_GROUPS = int(BOTTOM_N_GROUPS)
		self.BATCH_SIZE = BATCH_SIZE
		self.QUANTIZE_INPUTS = QUANTIZE_INPUTS
		
		self._build_loss_functions()


	def _init_weights_and_biases(self):
		for i in range(len(self.topology) - 1):
			fan_in, fan_out = int(self.topology[i]), int(self.topology[i + 1])
			#std = cp.sqrt(2.0 / fan_in) # HE initialization
			std =  cp.sqrt(1.0 / fan_in) # Xavier initialization

			W = self.rng.normal(0.0, std, size=(fan_in, fan_out)).astype(cp.float32)
			#b = self.rng.uniform(-cp.pi, cp.pi, size=(1, fan_out)).astype(cp.float32)
			b = cp.zeros((1, fan_out), dtype=cp.float32)
			#W = cp.random.normal(0.0, std, size=(fan_in, fan_out)).astype(cp.float32)
			#b = cp.random.uniform(-cp.pi, cp.pi, size=(1, fan_out)).astype(cp.float32)
			#b = cp.random.normal(0.1, 0.01, size=(1, fan_out)).astype(cp.float32)
			self.weights.append(W)
			self.bias.append(b)


	def _build_loss_functions(self):
		if self.loss_name in ("combined_euclidean", "wrapped_combined_euclidean"):
			self.loss_detail_fn, self.loss_fn = make_combined_loss_euclidean(self.loss_config)
		elif self.loss_name in ("combined", "wrapped_combined"):
			self.loss_detail_fn, self.loss_fn = make_combined_loss(self.loss_config)
		else:
			single_fn = LOSS_REGISTRY[self.loss_name]
			self.loss_detail_fn = None
			self.loss_fn = single_fn



	def _clip_grads(self, grad_W, grad_b):
		if self.grad_clip_norm is None:
			return grad_W, grad_b
		def clip(g):
			norm = cp.linalg.norm(g)
			if norm > self.grad_clip_norm and norm > 0:
				g *= self.grad_clip_norm / norm
			return g
		return clip(grad_W), clip(grad_b)



	def _apply_momentum_update(self, layer_idx, grad_W, grad_b):
		grad_W, grad_b = self._clip_grads(grad_W, grad_b)
		self.optimiser.step(self, layer_idx, grad_W, grad_b)


	def predict(self, X):
		"""Lightweight inference forward pass without caching activations or NaN scans."""
		for idx in range(self.size):
			self.netOuts[idx] = None
			self.netIns[idx] = None
		self.activated_output = None

		A = cp.atleast_2d(X).astype(cp.float32, copy=False)
		A = (A * cp.float32(1.0 / 127.5)) - cp.float32(1.0)

		for idx, W in enumerate(self.weights):
			Z = A @ W + self.bias[idx]
			if idx == self.size - 1:
				A = self.output_activation(Z)
			else:
				A = self.hidden_activation(Z)

		return A




	def feedforward(self, X):
		"""Forward pass with buffer reuse and NaN/Inf guard."""
		A = cp.atleast_2d(X).astype(cp.float32, copy=False)
		
		#A = (A / 255.0) # Normalise inputs to [0, 1]
		A = ((A / 127.5) - 1) # Normalise inputs [-1, 1]

		if not cp.isfinite(A).all():
			raise ValueError("Non-finite input to feedforward")
		for idx, W in enumerate(self.weights):
			b = self.bias[idx]
			self.netOuts[idx] = A                  # input activation to this layer
			Z = A @ W + b                          # pre-activation
			self.netIns[idx] = Z
			if idx == self.size - 1:
				A = self.output_activation(Z)
			else:
				A = self.hidden_activation(Z)
		self.activated_output = A
		return A



	def backprop(self, target_output, output):
		"""
		Backward pass:
		- delta starts at dL/dYhat elementwise-multiplied by output activation derivative.
		- for each hidden layer, delta = (delta @ W_next^T) * act'(Z_l)
		- grads: dW = A_{l-1}^T @ delta, db = sum(delta, axis=0)
		"""

		# Ensure delta buffer matches current output shape
		if self.delta_buf is None or self.delta_buf.shape != output.shape:
			self.delta_buf = cp.zeros_like(output)
		delta = self.delta_buf

		# Last layer delta
		d_err = self.loss_fn(target_output, output, derivative=True)
		d_act_out = self.output_activation(self.netIns[-1], derivative=True)
		cp.multiply(d_err, d_act_out, out=delta)

		# Backward through layers
		for layer in range(self.size - 1, -1, -1):
			# Gradients for current layer weights/bias
			# netOuts[layer] is A_{l-1} (or input X for first layer)
			A_prev = self.netOuts[layer]
			# Ensure grad buffers are correct shape (matches weights)
			needed_W_shape = (A_prev.shape[1], delta.shape[1])
			if self.grad_W_buf[layer].shape != needed_W_shape:
				self.grad_W_buf[layer] = cp.zeros(needed_W_shape, dtype=cp.float32)
			if self.grad_b_buf[layer].shape != (1, delta.shape[1]):
				self.grad_b_buf[layer] = cp.zeros((1, delta.shape[1]), dtype=cp.float32)

			cp.matmul(A_prev.T, delta, out=self.grad_W_buf[layer])            # (n_in, n_out)
			cp.sum(delta, axis=0, keepdims=True, out=self.grad_b_buf[layer])  # (1, n_out)

			# Apply update
			self._apply_momentum_update(layer, self.grad_W_buf[layer], self.grad_b_buf[layer])

			# Prepare delta for previous layer (skip after first layer)
			if layer > 0:
				W_cur = self.weights[layer]                # (n_in, n_out)
				# New delta: (bs, n_in)
				delta = cp.matmul(delta, W_cur.T)
				# Multiply by hidden activation derivative at previous layer pre-activation
				d_act_hidden = self.hidden_activation(self.netIns[layer - 1], derivative=True)
				cp.multiply(delta, d_act_hidden, out=delta)



	def save(self, path):
		
		data = {
			"GLOBAL_EPOCH": int(self.GLOBAL_EPOCH),
			"input_config": np.array(self.input_config, dtype=object),
			"topology": np.array(self.topology, dtype=np.int32),
			"learning_rate": float(self.learning_rate),
			"grad_clip_norm": float(self.grad_clip_norm if self.grad_clip_norm is not None else -1),
			"hidden_activation": _act_name(self.hidden_activation),
			"output_activation": _act_name(self.output_activation),
			"optimiser_state": self.optimiser.get_state(),
			"seed": int(self.seed),
			"model_name": str(self.model_name),
			"patch_size": int(self.patch_size),
			"ENABLE_GROUP_BATCHING": bool(self.ENABLE_GROUP_BATCHING),
			"GROUP_BATCH_SIZE": int(self.GROUP_BATCH_SIZE),
			"TOP_N_GROUPS": int(self.TOP_N_GROUPS),
			"BOTTOM_N_GROUPS": int(self.BOTTOM_N_GROUPS),
			"BATCH_SIZE": int(self.BATCH_SIZE),
			"QUANTIZE_INPUTS": bool(self.QUANTIZE_INPUTS),
			"loss_name": str(self.loss_name),
			"loss_config": np.array(self.loss_config, dtype=object),
		}
		
		
		for i, (W, b) in enumerate(zip(
			self.weights, 
			self.bias, 
			)):
			for name, arr in zip(["W", "b"], [W, b]):
				key = f"{name}{i}"
				safe = to_cpu(arr)
				if safe is not None:
					data[key] = safe
				else:
					with open(SAVE_ERROR_LOG_PATH, "a") as log:
						log.write(f"{key}: skipped due to invalid data\n")
		try:
			np.savez(path, **data)
			#print(f"[save] Model saved to {path}")
		except Exception as e:
			with open(SAVE_ERROR_LOG_PATH, "a") as log:
				log.write(f"[final save failure] {path}: {e}\n")



	@staticmethod
	def load(path):
		
		npz = np.load(path, allow_pickle=True)
		
		if ENABLE_SET_LR:
			lr = LEARNING_RATE
		else:
			lr = float(npz["learning_rate"])
		
		

		topology = npz["topology"].tolist()
		gcn = float(npz["grad_clip_norm"])
		gcn = None if gcn < 0 else gcn
		h_act = npz["hidden_activation"].item()
		o_act = npz["output_activation"].item()
		
		model_name = str(npz["model_name"])
		patch_size = int(npz["patch_size"])


		if "input_config" in npz:
			input_config = npz["input_config"].tolist()
			os.makedirs(os.path.dirname(INPUT_CONFIG_PATH), exist_ok=True)
			with open(INPUT_CONFIG_PATH, "w") as f:
				json.dump(input_config, f, indent=4)

		if "loss_name" in npz:
			loss_name = str(npz["loss_name"].item())
		else:
			loss_name = str(LOSS_NAME)

		if "loss_config" in npz:
			loss_config = [(str(n), float(w)) for n, w in npz["loss_config"].tolist()]
		else:
			loss_config = LOSS_CONFIG
		
		nn = NeuralNet(topology, model_name, patch_size, lr, h_act, o_act, gcn, input_config=input_config, loss_name=loss_name, loss_config=loss_config)
		
		if "ENABLE_GROUP_BATCHING" in npz:
			nn.ENABLE_GROUP_BATCHING = bool(npz["ENABLE_GROUP_BATCHING"])
		else:
			nn.ENABLE_GROUP_BATCHING = False

		if "GROUP_BATCH_SIZE" in npz:
			nn.GROUP_BATCH_SIZE = int(npz["GROUP_BATCH_SIZE"])
		else:
			nn.GROUP_BATCH_SIZE = GROUP_BATCH_SIZE

		if "TOP_N_GROUPS" in npz:
			nn.TOP_N_GROUPS = int(npz["TOP_N_GROUPS"])
		else:
			nn.TOP_N_GROUPS = 1

		if "BOTTOM_N_GROUPS" in npz:
			nn.BOTTOM_N_GROUPS = int(npz["BOTTOM_N_GROUPS"])
		else:
			nn.BOTTOM_N_GROUPS = 0

		if "BATCH_SIZE" in npz:
			nn.BATCH_SIZE = int(npz["BATCH_SIZE"])
		else:
			nn.BATCH_SIZE = BATCH_SIZE

		if "QUANTIZE_INPUTS" in npz:
			nn.QUANTIZE_INPUTS = bool(npz["QUANTIZE_INPUTS"])
		else:
			nn.QUANTIZE_INPUTS = True


		if "GLOBAL_EPOCH" in npz:
			nn.GLOBAL_EPOCH = int(npz["GLOBAL_EPOCH"])
		else:
			nn.GLOBAL_EPOCH = int(0)
			
		if "seed" in npz:
			nn.seed = int(npz["seed"])
		



		for i in range(len(topology) - 1):
			nn.weights[i] = to_device(npz[f"W{i}"]).astype(cp.float32, copy=False)
			nn.bias[i]    = to_device(npz[f"b{i}"]).astype(cp.float32, copy=False)
			
		nn.optimiser = OPTIMISER_REGISTRY.get(npz["optimiser_state"].item()["name"])(OPTIMISER)
		nn.optimiser.load_state(npz["optimiser_state"].item())
		
		
		print(f"[load] Model loaded from {path}")
		return nn





	def to_state(self):

		return {
			"GLOBAL_EPOCH": int(self.GLOBAL_EPOCH),
			"input_config": self.input_config,
			"topology": list(self.topology),
			"learning_rate": float(self.learning_rate),
			"grad_clip_norm": float(self.grad_clip_norm if self.grad_clip_norm is not None else -1),
			"hidden_activation": _act_name(self.hidden_activation),
			"output_activation": _act_name(self.output_activation),
			"optimiser_state": self.optimiser.get_state(),
			"seed": int(self.seed),
			"weights": [to_cpu(W) for W in self.weights],
			"bias": [to_cpu(b) for b in self.bias],
			"model_name": self.model_name,
			"patch_size": self.patch_size,
			"ENABLE_GROUP_BATCHING": bool(self.ENABLE_GROUP_BATCHING),
			"GROUP_BATCH_SIZE": int(self.GROUP_BATCH_SIZE),
			"TOP_N_GROUPS": int(self.TOP_N_GROUPS),
			"BOTTOM_N_GROUPS": int(self.BOTTOM_N_GROUPS),
			"BATCH_SIZE": int(self.BATCH_SIZE),
			"QUANTIZE_INPUTS": bool(self.QUANTIZE_INPUTS),
			"loss_name": str(self.loss_name),
			"loss_config": [(str(n), float(w)) for n, w in self.loss_config],
		}

	@classmethod
	def from_state(cls, state):

		topology = state["topology"]
		lr = state["learning_rate"]
		gcn = state["grad_clip_norm"]
		gcn = None if gcn < 0 else gcn
		h_act = state["hidden_activation"]
		o_act = state["output_activation"]
		input_config = state["input_config"]
		model_name = state["model_name"]
		patch_size = state["patch_size"]
		loss_name = state["loss_name"]
		loss_config = state["loss_config"]

		nn = NeuralNet(topology, model_name, patch_size, lr, h_act, o_act, gcn, seed=state["seed"], input_config=input_config, loss_name=loss_name, loss_config=loss_config)

		nn.ENABLE_GROUP_BATCHING = bool(state["ENABLE_GROUP_BATCHING"])
		nn.GROUP_BATCH_SIZE = int(state["GROUP_BATCH_SIZE"])
		nn.TOP_N_GROUPS = int(state["TOP_N_GROUPS"])
		nn.BOTTOM_N_GROUPS = int(state["BOTTOM_N_GROUPS"])
		nn.BATCH_SIZE = int(state["BATCH_SIZE"])
		nn.QUANTIZE_INPUTS = bool(state["QUANTIZE_INPUTS"])

		nn.GLOBAL_EPOCH = int(state["GLOBAL_EPOCH"])
		nn.seed = state["seed"]

		# restore weights/bias
		nn.weights = [to_device(W).astype(cp.float32, copy=False) for W in state["weights"]]
		nn.bias    = [to_device(b).astype(cp.float32, copy=False) for b in state["bias"]]

		# restore optimiser
		nn.optimiser = OPTIMISER_REGISTRY.get(state["optimiser_state"]["name"])(OPTIMISER)
		nn.optimiser.load_state(state["optimiser_state"])

		return nn