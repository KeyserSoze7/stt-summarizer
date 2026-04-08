"""
QLoRA fine-tuning for Qwen2.5-3B-Instruct on meeting summarization.
This script runs INSIDE the Modal container — do not execute locally.
Called by modal_app.py via @app.function.
"""

import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig
from huggingface_hub import login

# Import our dataset builder (co-located in training/)
from dataset import build_dataset


# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_ID   = "Qwen/Qwen2.5-3B-Instruct"
OUTPUT_DIR = "/runs/qwen-meeting-summarizer"   # inside Modal volume
HF_REPO    = os.environ["HF_REPO_ID"]          # e.g. "yourname/qwen-meeting-summarizer"
HF_TOKEN   = os.environ["HF_TOKEN"]


# ── QLoRA / BitsAndBytes config ────────────────────────────────────────────────
bnb_config = BitsAndBytesConfig(
    load_in_4bit               = True,
    bnb_4bit_use_double_quant  = True,       # nested quantization → saves ~0.4 bits/param
    bnb_4bit_quant_type        = "nf4",      # NormalFloat4 — optimal for normally distributed weights
    bnb_4bit_compute_dtype     = torch.bfloat16,
)

lora_config = LoraConfig(
    task_type        = TaskType.CAUSAL_LM,
    r                = 16,           # rank — controls adapter capacity
    lora_alpha       = 32,           # scaling factor (alpha/r = 2 is standard)
    lora_dropout     = 0.05,
    bias             = "none",
    # Target the attention projection matrices + feed-forward gates
    target_modules   = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)


# ── Training hyperparameters ───────────────────────────────────────────────────
sft_config = SFTConfig(
    output_dir              = OUTPUT_DIR,
    num_train_epochs        = 3,
    per_device_train_batch_size  = 4,
    per_device_eval_batch_size   = 4,
    gradient_accumulation_steps  = 4,   # effective batch size = 16
    gradient_checkpointing       = True,
    optim                        = "paged_adamw_8bit",   # memory-efficient
    learning_rate                = 2e-4,
    lr_scheduler_type            = "cosine",
    warmup_ratio                 = 0.05,
    max_seq_length               = 1400,
    fp16                         = False,
    bf16                         = True,
    logging_steps                = 25,
    eval_strategy                = "steps",
    eval_steps                   = 100,
    save_strategy                = "steps",
    save_steps                   = 200,
    save_total_limit             = 2,
    load_best_model_at_end       = True,
    metric_for_best_model        = "eval_loss",
    report_to                    = "none",   # swap to "wandb" if you add wandb
    dataset_text_field           = "text",   # SFTTrainer reads this column
)


# ── Main training function ─────────────────────────────────────────────────────
def train():
    print("=" * 60)
    print("Qwen2.5-3B-Instruct QLoRA Fine-tuning")
    print("=" * 60)

    # Auth
    login(token=HF_TOKEN)

    # ── Tokenizer ──
    print("\n[1/5] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token     = tokenizer.eos_token
    tokenizer.padding_side  = "right"   # important for causal LM training

    # ── Model ──
    print("[2/5] Loading model in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config = bnb_config,
        device_map          = "auto",
        trust_remote_code   = True,
        torch_dtype         = torch.bfloat16,
    )
    model.config.use_cache = False   # disable KV cache during training
    model.config.pretraining_tp = 1  # disable tensor parallelism splitting
    model.enable_input_require_grads()  # required for gradient checkpointing with QLoRA

    # ── Apply LoRA ──
    print("[3/5] Applying LoRA adapters...")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    # Expected output: ~0.5% of parameters trainable (~14M / 3B)

    # ── Datasets ──
    print("[4/5] Building datasets...")
    train_dataset = build_dataset("train")
    eval_dataset  = build_dataset("validation")
    print(f"  Train: {len(train_dataset)} | Eval: {len(eval_dataset)}")

    # ── Trainer ──
    print("[5/5] Starting training...")
    trainer = SFTTrainer(
        model           = model,
        args            = sft_config,
        train_dataset   = train_dataset,
        eval_dataset    = eval_dataset,
        processing_class= tokenizer,
    )

    trainer.train()

    # ── Save adapter locally ──
    print("\n[Done] Saving LoRA adapter locally...")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # ── Push to HuggingFace Hub ──
    print(f"[Done] Pushing adapter to HF Hub: {HF_REPO}")
    trainer.model.push_to_hub(HF_REPO, token=HF_TOKEN, private=False)
    tokenizer.push_to_hub(HF_REPO,     token=HF_TOKEN, private=False)

    print(f"\n✅ Adapter saved to HuggingFace: https://huggingface.co/{HF_REPO}")
    print(f"   Load with: PeftModel.from_pretrained(base_model, '{HF_REPO}')")


if __name__ == "__main__":
    train()
