from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BigramConfig:
	vocab_size: int
	block_size: int
	device: str = "cpu"


class BigramLanguageModel(nn.Module):
	"""A minimal bigram language model.

	Predicts the next token logits directly from the current token via a learned embedding table.
	This is intentionally tiny and easy to understand.
	"""

	def __init__(self, config: BigramConfig) -> None:
		super().__init__()
		self.config = config
		self.token_embedding_table = nn.Embedding(config.vocab_size, config.vocab_size)

	def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor | None]:
		# idx: (batch, time)
		logits = self.token_embedding_table(idx)  # (batch, time, vocab)
		loss = None
		if targets is not None:
			# Flatten for cross-entropy
			B, T, C = logits.shape
			logits_flat = logits.view(B * T, C)
			targets_flat = targets.view(B * T)
			loss = F.cross_entropy(logits_flat, targets_flat)
		return logits, loss

	@torch.no_grad()
	def generate(
		self,
		idx: torch.Tensor,
		max_new_tokens: int,
		temperature: float = 1.0,
		top_k: int | None = None,
		top_p: float | None = None,
	) -> torch.Tensor:
		"""Generate tokens using adjustable sampling.

		- temperature: >1.0 makes output more random; <1.0 makes it more conservative
		- top_k: keep only the K most likely tokens before sampling
		- top_p: nucleus sampling; keep smallest set whose cumulative prob >= p
		"""

		def apply_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
			if k is None or k <= 0 or k >= logits.size(-1):
				return logits
			values, _ = torch.topk(logits, k)
			cutoff = values[:, [-1]]  # (B, 1)
			masked = logits.clone()
			masked[logits < cutoff] = -float("inf")
			return masked

		def apply_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
			if p is None or p <= 0.0 or p >= 1.0:
				return logits
			sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
			sorted_probs = F.softmax(sorted_logits, dim=-1)
			cumulative = torch.cumsum(sorted_probs, dim=-1)
			# Mask tokens where cumulative prob exceeds p, but keep the first above-threshold token
			mask = cumulative > p
			# shift mask right to keep first token above threshold
			shifted_mask = mask.clone()
			shifted_mask[..., 1:] = mask[..., :-1]
			shifted_mask[..., 0] = False
			mask_indices = sorted_indices[shifted_mask]
			masked = logits.clone()
			masked.view(-1)[mask_indices.view(-1)] = -float("inf")
			return masked

		for _ in range(max_new_tokens):
			idx_cond = idx[:, -self.config.block_size :]
			logits, _ = self(idx_cond)
			logits = logits[:, -1, :]
			if temperature is not None and temperature > 0.0:
				logits = logits / temperature
			logits = apply_top_k(logits, top_k if top_k is not None else 0)
			logits = apply_top_p(logits, top_p if top_p is not None else 0.0)
			probs = F.softmax(logits, dim=-1)
			next_idx = torch.multinomial(probs, num_samples=1)
			idx = torch.cat([idx, next_idx], dim=1)
		return idx



# ------------------------------
# Tiny Transformer Language Model
# ------------------------------


@dataclass
class TransformerConfig:
	vocab_size: int
	block_size: int
	n_embd: int = 128
	n_head: int = 4
	n_layer: int = 2
	dropout: float = 0.0
	device: str = "cpu"
	tie_weights: bool = True


class CausalSelfAttention(nn.Module):
	def __init__(self, n_embd: int, n_head: int, dropout: float, block_size: int) -> None:
		super().__init__()
		assert n_embd % n_head == 0
		self.n_head = n_head
		self.head_dim = n_embd // n_head
		self.key = nn.Linear(n_embd, n_embd)
		self.query = nn.Linear(n_embd, n_embd)
		self.value = nn.Linear(n_embd, n_embd)
		self.proj = nn.Linear(n_embd, n_embd)
		self.attn_drop = nn.Dropout(dropout)
		self.resid_drop = nn.Dropout(dropout)
		self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		B, T, C = x.size()
		k = self.key(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hs)
		q = self.query(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
		v = self.value(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

		att = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # (B, nh, T, T)
		att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
		att = F.softmax(att, dim=-1)
		att = self.attn_drop(att)
		y = att @ v  # (B, nh, T, hs)
		y = y.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
		y = self.resid_drop(self.proj(y))
		return y


class TransformerBlock(nn.Module):
	def __init__(self, n_embd: int, n_head: int, dropout: float, block_size: int) -> None:
		super().__init__()
		self.ln1 = nn.LayerNorm(n_embd)
		self.ln2 = nn.LayerNorm(n_embd)
		self.attn = CausalSelfAttention(n_embd, n_head, dropout, block_size)
		self.mlp = nn.Sequential(
			nn.Linear(n_embd, 4 * n_embd),
			nn.GELU(),
			nn.Linear(4 * n_embd, n_embd),
			nn.Dropout(dropout),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = x + self.attn(self.ln1(x))
		x = x + self.mlp(self.ln2(x))
		return x


class TinyTransformerLM(nn.Module):
	def __init__(self, config: TransformerConfig) -> None:
		super().__init__()
		self.config = config
		self.token_embed = nn.Embedding(config.vocab_size, config.n_embd)
		self.pos_embed = nn.Embedding(config.block_size, config.n_embd)
		self.drop = nn.Dropout(config.dropout)
		self.blocks = nn.ModuleList([
			TransformerBlock(config.n_embd, config.n_head, config.dropout, config.block_size)
			for _ in range(config.n_layer)
		])
		self.ln_f = nn.LayerNorm(config.n_embd)
		self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
		if config.tie_weights:
			self.head.weight = self.token_embed.weight

	def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor | None]:
		B, T = idx.size()
		assert T <= self.config.block_size
		pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
		tok = self.token_embed(idx)
		pos = self.pos_embed(pos)
		x = self.drop(tok + pos)
		for block in self.blocks:
			x = block(x)
		x = self.ln_f(x)
		logits = self.head(x)
		loss = None
		if targets is not None:
			B, T, C = logits.shape
			loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
		return logits, loss

	@torch.no_grad()
	def generate(
		self,
		idx: torch.Tensor,
		max_new_tokens: int,
		temperature: float = 1.0,
		top_k: int | None = None,
		top_p: float | None = None,
	) -> torch.Tensor:
		def apply_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
			if k is None or k <= 0 or k >= logits.size(-1):
				return logits
			values, _ = torch.topk(logits, k)
			cutoff = values[:, [-1]]
			masked = logits.clone()
			masked[logits < cutoff] = -float("inf")
			return masked

		def apply_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
			if p is None or p <= 0.0 or p >= 1.0:
				return logits
			sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
			sorted_probs = F.softmax(sorted_logits, dim=-1)
			cumulative = torch.cumsum(sorted_probs, dim=-1)
			mask = cumulative > p
			shifted_mask = mask.clone()
			shifted_mask[..., 1:] = mask[..., :-1]
			shifted_mask[..., 0] = False
			mask_indices = sorted_indices[shifted_mask]
			masked = logits.clone()
			masked.view(-1)[mask_indices.view(-1)] = -float("inf")
			return masked

		for _ in range(max_new_tokens):
			idx_cond = idx[:, -self.config.block_size :]
			logits, _ = self(idx_cond)
			logits = logits[:, -1, :]
			if temperature is not None and temperature > 0.0:
				logits = logits / temperature
			logits = apply_top_k(logits, top_k if top_k is not None else 0)
			logits = apply_top_p(logits, top_p if top_p is not None else 0.0)
			probs = F.softmax(logits, dim=-1)
			next_idx = torch.multinomial(probs, num_samples=1)
			idx = torch.cat([idx, next_idx], dim=1)
		return idx

