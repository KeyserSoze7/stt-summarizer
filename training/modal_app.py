"""
modal_app.py - Modal entrypoint for the full training pipeline.

Usage:
  modal run modal_app.py              # full training
  modal run modal_app.py::trial_run   # 500-step smoke test (~$1.50)
  modal run modal_app.py::run_eval    # ROUGE evaluation only

Setup (run once locally):
  pip install modal
  modal token new
  modal secret create hf-secret HF_TOKEN=<your_token> HF_REPO_ID=<yourname/repo>
"""

import modal
import os

# ── Image: all deps + local training scripts baked in ───────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install([
        "torch==2.4.0",
        "torchvision",
        "torchaudio",
        "transformers==4.46.3",
        "datasets==3.1.0",
        "peft==0.13.2",
        "trl==0.12.1",
        "accelerate==1.1.1",
        "bitsandbytes==0.44.1",
        "huggingface_hub",
        "rouge-score",
        "bert-score",
        "nltk",
        "sentencepiece",
    ])
    .run_commands(
        "python -c \"import nltk; nltk.download('punkt'); nltk.download('punkt_tab')\""
    )
    # Copy local training scripts into the image at build time
    .add_local_file("dataset.py", "/root/dataset.py")
    .add_local_file("train.py",   "/root/train.py")
    .add_local_file("eval.py",    "/root/eval.py")
)

# ── Persistent volume for checkpoints ───────────────────────────────────────
volume = modal.Volume.from_name("meeting-summarizer-runs", create_if_missing=True)

# ── App ──────────────────────────────────────────────────────────────────────
app = modal.App("meeting-summarizer", image=image)


# ── Full training run ────────────────────────────────────────────────────────
@app.function(
    gpu="A10G",
    timeout=60 * 60 * 4,
    memory=32768,
    volumes={"/runs": volume},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_training():
    import sys
    sys.path.insert(0, "/root")
    from train import train
    train()


# ── Trial run: 500 steps only ────────────────────────────────────────────────
@app.function(
    gpu="A10G",
    timeout=60 * 60 * 1,
    memory=32768,
    volumes={"/runs": volume},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def trial_run():
    import sys
    sys.path.insert(0, "/root")
    import train as train_module

    train_module.sft_config.max_steps        = 500
    train_module.sft_config.eval_steps       = 100
    train_module.sft_config.save_steps       = 250
    train_module.sft_config.num_train_epochs = 999  # max_steps takes precedence
    train_module.sft_config.output_dir       = "/runs/trial-run"

    print("TRIAL RUN - 500 steps only")
    train_module.train()


# ── Evaluation ───────────────────────────────────────────────────────────────
@app.function(
    gpu="A10G",
    timeout=60 * 60 * 1,
    memory=32768,
    volumes={"/runs": volume},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_eval():
    import sys
    sys.path.insert(0, "/root")
    from eval import evaluate
    evaluate()


# ── Default entrypoint ───────────────────────────────────────────────────────
@app.local_entrypoint()
def main():
    print("Launching full training run on Modal A10G...")
    run_training.remote()
