from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import torch
import torch.optim as optim
from tqdm import tqdm

from slm.tokenizer import CharTokenizer
from slm.model import BigramLanguageModel, BigramConfig, TinyTransformerLM, TransformerConfig
from slm.data import DataConfig, build_dataset, batch_iterator


def read_text(path: Path) -> str:
	return path.read_text(encoding="utf-8")


def save_checkpoint(run_dir: Path, model: torch.nn.Module, tokenizer: CharTokenizer, meta: dict | None = None) -> None:
	(run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
	# Model
	torch.save(model.state_dict(), run_dir / "checkpoints" / "model.pt")
	# Tokenizer
	tokenizer.save_json(str(run_dir / "checkpoints" / "tokenizer.json"))
	# Meta/config
	if meta is not None:
		(run_dir / "checkpoints" / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_or_create_tokenizer(run_dir: Path, text: str) -> CharTokenizer:
	tok_path = run_dir / "checkpoints" / "tokenizer.json"
	if tok_path.exists():
		return CharTokenizer.load_json(str(tok_path))
	tok = CharTokenizer()
	tok.fit(text)
	return tok


def main() -> None:
	parser = argparse.ArgumentParser(description="Train a tiny language model")
	parser.add_argument("--data-path", type=str, required=True, help="Path to input text file")
	parser.add_argument("--run-dir", type=str, required=True, help="Directory to save checkpoints and logs")
	parser.add_argument("--epochs", type=int, default=3)
	parser.add_argument("--batch-size", type=int, default=64)
	parser.add_argument("--block-size", type=int, default=64)
	parser.add_argument("--lr", type=float, default=1e-2)
	parser.add_argument("--device", type=str, default="cpu")
	parser.add_argument("--model", type=str, default="bigram", choices=["bigram", "transformer"], help="Model type")
	parser.add_argument("--n-embd", type=int, default=128)
	parser.add_argument("--n-head", type=int, default=4)
	parser.add_argument("--n-layer", type=int, default=2)
	parser.add_argument("--dropout", type=float, default=0.0)
	args = parser.parse_args()

	data_path = Path(args.data_path)
	run_dir = Path(args.run_dir)
	run_dir.mkdir(parents=True, exist_ok=True)

	device = args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu"

	text = read_text(data_path)
	tokenizer = load_or_create_tokenizer(run_dir, text)
	encoded = torch.tensor(tokenizer.encode(text), dtype=torch.long)

	data_conf = DataConfig(block_size=args.block_size, batch_size=args.batch_size, device=device)
	X, Y = build_dataset(encoded, data_conf)

	if args.model == "bigram":
		model_conf = BigramConfig(vocab_size=tokenizer.vocab_size(), block_size=args.block_size, device=device)
		model = BigramLanguageModel(model_conf).to(device)
		meta = {"model": "bigram", "config": model_conf.__dict__}
	else:
		model_conf = TransformerConfig(
			vocab_size=tokenizer.vocab_size(),
			block_size=args.block_size,
			n_embd=args.n_embd,
			n_head=args.n_head,
			n_layer=args.n_layer,
			dropout=args.dropout,
			device=device,
		)
		model = TinyTransformerLM(model_conf).to(device)
		meta = {"model": "transformer", "config": model_conf.__dict__}

	optimizer = optim.AdamW(model.parameters(), lr=args.lr)

	for epoch in range(1, args.epochs + 1):
		total_loss = 0.0
		num_batches = 0
		for xb, yb in tqdm(batch_iterator(X, Y, args.batch_size), desc=f"epoch {epoch}"):
			xb = xb.to(device)
			yb = yb.to(device)
			optimizer.zero_grad(set_to_none=True)
			_, loss = model(xb, yb)
			assert loss is not None
			loss.backward()
			optimizer.step()
			total_loss += float(loss.item())
			num_batches += 1
		avg_loss = total_loss / max(1, num_batches)
		print(f"epoch {epoch} avg_loss={avg_loss:.4f}")

	save_checkpoint(run_dir, model, tokenizer, meta)
	print(f"Saved checkpoint to {run_dir / 'checkpoints'}")


if __name__ == "__main__":
	main()


