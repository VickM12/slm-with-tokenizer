from __future__ import annotations

import argparse
from pathlib import Path

import torch

from slm.tokenizer import CharTokenizer
from slm.model import BigramLanguageModel, BigramConfig, TinyTransformerLM, TransformerConfig


def load_checkpoint(run_dir: Path):
	ckpt_dir = run_dir / "checkpoints"
	tokenizer = CharTokenizer.load_json(str(ckpt_dir / "tokenizer.json"))
	# Read config to decide which model to build
	config_path = ckpt_dir / "config.json"
	if config_path.exists():
		import json
		meta = json.loads(config_path.read_text(encoding="utf-8"))
		if meta.get("model") == "transformer":
			conf = meta.get("config", {})
			model = TinyTransformerLM(TransformerConfig(**{
				"vocab_size": tokenizer.vocab_size(),
				"block_size": conf.get("block_size", 64),
				"n_embd": conf.get("n_embd", 128),
				"n_head": conf.get("n_head", 4),
				"n_layer": conf.get("n_layer", 2),
				"dropout": conf.get("dropout", 0.0),
			}))
		else:
			conf = meta.get("config", {})
			model = BigramLanguageModel(BigramConfig(vocab_size=tokenizer.vocab_size(), block_size=conf.get("block_size", 64)))
	else:
		# Backward-compatibility: default to bigram with block_size 64
		model = BigramLanguageModel(BigramConfig(vocab_size=tokenizer.vocab_size(), block_size=64))
	model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location="cpu"))
	model.eval()
	return model, tokenizer


def main() -> None:
	parser = argparse.ArgumentParser(description="Generate text from a trained bigram model")
	parser.add_argument("--run-dir", type=str, required=True)
	parser.add_argument("--prompt", type=str, default="")
	parser.add_argument("--max-new-tokens", type=int, default=200)
	parser.add_argument("--temperature", type=float, default=1.0)
	parser.add_argument("--top-k", type=int, default=0, help="0 disables; otherwise keep top-k tokens")
	parser.add_argument("--top-p", type=float, default=0.0, help="0 disables; nucleus probability threshold")
	args = parser.parse_args()

	run_dir = Path(args.run_dir)
	model, tokenizer = load_checkpoint(run_dir)

	start_ids = tokenizer.encode(args.prompt)
	if not start_ids:
		start_ids = [0]
	idx = torch.tensor([start_ids], dtype=torch.long)

	with torch.no_grad():
		out = model.generate(
			idx,
			max_new_tokens=args.max_new_tokens,
			temperature=args.temperature,
			top_k=(args.top_k if args.top_k > 0 else None),
			top_p=(args.top_p if args.top_p > 0 else None),
		)

	text = tokenizer.decode(out[0].tolist())
	print(text)


if __name__ == "__main__":
	main()


