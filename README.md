## Small Language Model (SLM) with a Simple Tokenizer

This repo contains an educational, minimal small language model (SLM) implemented in Python with PyTorch, plus a simple character-level tokenizer. It is designed for developers who want to learn the end-to-end flow: tokenize text, train a tiny model, and generate text.

### Features
- **Tokenizer**: Simple character-level tokenizer that learns directly from your corpus
- **Model**: Minimal bigram language model (single-embedding prediction) for clarity
- **Training**: Tiny training loop with evaluation and checkpoint saving
- **Generation**: Sample text from a trained checkpoint

### Quickstart (Windows PowerShell)
1) Create and activate a virtual environment:
```powershell
py -3 -m venv .venv
./.venv/Scripts/Activate.ps1
```

2) Install dependencies:
```powershell
pip install -r requirements.txt
```

3) Prepare a training text file, e.g., `data/input.txt` (create the folder and file):
```powershell
New-Item -ItemType Directory -Path data -Force | Out-Null
Set-Content -Path data/input.txt -Value "hello world\nthis is a tiny corpus\nfor a tiny model"
```

4) Train the tokenizer and model:
```powershell
python train.py --data-path data/input.txt --run-dir runs/example --epochs 3 --batch-size 64 --block-size 64
```

5) Generate text from the trained model:
```powershell
python generate.py --run-dir runs/example --max-new-tokens 200 --prompt "hello "
```

### Project Layout
```
slm-with-tokenizer/
├─ slm/
│  ├─ __init__.py
│  ├─ tokenizer.py          # character-level tokenizer
│  ├─ model.py              # minimal bigram language model
│  └─ data.py               # data helpers
├─ train.py                 # training script
├─ generate.py              # text generation script
├─ requirements.txt
├─ .gitignore
└─ .venv/                   # local virtual environment (ignored by git)
```

### Notes
- This code is intentionally minimal and optimized for readability. It is not intended for production.
- The `.venv` directory is created locally and ignored by git.
- Bring your own text data; the tokenizer learns from whatever you provide.

### License
MIT


