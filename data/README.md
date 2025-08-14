# Data

This folder contains a tiny, mixed-style text corpus for training and experimenting with the educational SLM in this repo.

Files:
- `input.txt`: Small public-domain style text with stories, dialogues, lists, punctuation, and numbers. Suitable for quick experiments.

Usage:
```powershell
python train.py --data-path data/input.txt --run-dir runs/example --epochs 3 --batch-size 64 --block-size 64
```

Feel free to replace `input.txt` with your own corpus. The character-level tokenizer will adapt to whatever characters appear in your data.


