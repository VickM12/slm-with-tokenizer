from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class DataConfig:
	block_size: int = 64
	batch_size: int = 64
	device: str = "cpu"


def build_dataset(encoded: torch.Tensor, config: DataConfig) -> Tuple[torch.Tensor, torch.Tensor]:
	"""Create input-target pairs for next-token prediction.

	Returns tensors of shape (num_samples, block_size) each.
	"""
	# Ensure 1D
	assert encoded.dim() == 1
	num_total = encoded.size(0)
	num_samples = max(0, num_total - config.block_size)
	if num_samples == 0:
		raise ValueError("Not enough tokens to build a dataset; provide a longer corpus or reduce block_size")

	# Windows-friendly tensor ops
	inputs = torch.stack([encoded[i : i + config.block_size] for i in range(num_samples)])
	targets = torch.stack([encoded[i + 1 : i + 1 + config.block_size] for i in range(num_samples)])
	return inputs.to(config.device), targets.to(config.device)


def batch_iterator(x: torch.Tensor, y: torch.Tensor, batch_size: int):
	num = x.size(0)
	for i in range(0, num, batch_size):
		j = min(i + batch_size, num)
		yield x[i:j], y[i:j]


