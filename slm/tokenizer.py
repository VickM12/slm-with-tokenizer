from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class CharTokenizerConfig:
	unknown_token: str = "\uFFFD"  # Unicode Replacement Character


class CharTokenizer:
	"""A minimal character-level tokenizer.

	- Learns a vocabulary from the corpus characters
	- Encodes strings into integer ids
	- Decodes integer ids back into strings

	This is intentionally simple for educational clarity.
	"""

	def __init__(self, config: CharTokenizerConfig | None = None) -> None:
		self.config = config or CharTokenizerConfig()
		self.stoi: Dict[str, int] = {}
		self.itos: List[str] = []

	def fit(self, text: str) -> None:
		chars = sorted(list(set(text)))
		self.itos = list(chars)
		self.stoi = {ch: i for i, ch in enumerate(self.itos)}

	def encode(self, text: str) -> List[int]:
		ids: List[int] = []
		for ch in text:
			if ch in self.stoi:
				ids.append(self.stoi[ch])
			else:
				# Unknown characters are mapped to a dynamic unknown token id
				# If the corpus didn't include this char, we fall back to replacement char
				repl = self.config.unknown_token
				if repl not in self.stoi:
					# Add lazily so decoding works round-trip for unknowns
					self.stoi[repl] = len(self.itos)
					self.itos.append(repl)
				ids.append(self.stoi[repl])
		return ids

	def decode(self, ids: List[int]) -> str:
		out_chars: List[str] = []
		for i in ids:
			if 0 <= i < len(self.itos):
				out_chars.append(self.itos[i])
			else:
				out_chars.append(self.config.unknown_token)
		return "".join(out_chars)

	def vocab_size(self) -> int:
		return len(self.itos)

	def to_dict(self) -> Dict:
		return {
			"type": "char",
			"unknown_token": self.config.unknown_token,
			"vocab": self.itos,
		}

	@classmethod
	def from_dict(cls, d: Dict) -> "CharTokenizer":
		tok = cls(CharTokenizerConfig(unknown_token=d.get("unknown_token", "\uFFFD")))
		tok.itos = list(d["vocab"])  # ensure list copy
		tok.stoi = {ch: i for i, ch in enumerate(tok.itos)}
		return tok

	def save_json(self, path: str) -> None:
		with open(path, "w", encoding="utf-8") as f:
			json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

	@classmethod
	def load_json(cls, path: str) -> "CharTokenizer":
		with open(path, "r", encoding="utf-8") as f:
			return cls.from_dict(json.load(f))


