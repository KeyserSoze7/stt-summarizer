"""
eval.py — ROUGE + BERTScore evaluation of the fine-tuned adapter
vs the base Qwen2.5-3B-Instruct (zero-shot baseline).

Runs inside Modal container via modal_app.py::run_eval.
"""

import os
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from rouge_score import rouge_scorer
from bert_score import score as bert_score
from huggingface_hub import login

from dataset import build_dataset, build_prompt

MODEL_ID     = "Qwen/Qwen2.5-3B-Instruct"
HF_REPO      = os.environ["HF_REPO_ID"]
HF_TOKEN     = os.environ["HF_TOKEN"]
ADAPTER_DIR  = "/runs/qwen-meeting-summarizer"
EVAL_SAMPLES = 50
MAX_NEW_TOKENS = 256


def load_model(use_adapter: bool):
    bnb = BitsAndBytesConfig(
        load_in_4bit              = True,
        bnb_4bit_use_double_quant = True,
        bnb_4bit_quant_type       = "nf4",
        bnb_4bit_compute_dtype    = torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config = bnb,
        device_map          = "auto",
        torch_dtype         = torch.bfloat16,
        trust_remote_code   = True,
    )
    if use_adapter:
        adapter_path = ADAPTER_DIR if os.path.exists(ADAPTER_DIR) else HF_REPO
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.eval()
    return model


def generate(model, tokenizer, transcript: str) -> str:
    prompt = build_prompt(transcript, summary=None)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1100)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens = MAX_NEW_TOKENS,
            do_sample      = False,
            temperature    = 1.0,
            pad_token_id   = tokenizer.eos_token_id,
        )

    input_len  = inputs["input_ids"].shape[1]
    new_tokens = output_ids[0][input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def compute_rouge(predictions, references):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    agg = {"rouge1": 0, "rouge2": 0, "rougeL": 0}
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        for k in agg:
            agg[k] += scores[k].fmeasure
    n = len(predictions)
    return {k: round(v / n * 100, 2) for k, v in agg.items()}


def evaluate():
    login(token=HF_TOKEN)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Load validation set and parse transcript/reference pairs from stored prompts
    from dataset import load_highlightsum, load_qmsum
    import random
    random.seed(42)

    hs_raw    = load_highlightsum(tokenizer, "validation")
    qmsum_raw = load_qmsum(tokenizer,        "validation")
    raw_pairs = hs_raw + qmsum_raw
    random.shuffle(raw_pairs)
    raw_pairs = raw_pairs[:EVAL_SAMPLES]

    transcripts, references = [], []
    for item in raw_pairs:
        full = item["text"]
        start_marker = "Summarize the following transcript:\n\n"
        t_start = full.find(start_marker) + len(start_marker)
        t_end   = full.find("<|im_end|>", t_start)
        transcript = full[t_start:t_end].strip()

        a_start  = full.find("<|im_start|>assistant\n") + len("<|im_start|>assistant\n")
        a_end    = full.rfind("<|im_end|>")
        reference = full[a_start:a_end].strip()

        if transcript and reference:
            transcripts.append(transcript)
            references.append(reference)

    print(f"\nEvaluating on {len(transcripts)} samples...")
    print("=" * 60)

    results = {}
    for label, use_adapter in [("Base (zero-shot)", False), ("Fine-tuned (+LoRA)", True)]:
        print(f"\n→ {label}")
        model = load_model(use_adapter)
        preds = []
        for i, t in enumerate(transcripts):
            preds.append(generate(model, tokenizer, t))
            if i % 10 == 0:
                print(f"  [{i+1}/{len(transcripts)}]")

        rouge  = compute_rouge(preds, references)
        P, R, F = bert_score(preds, references, lang="en", verbose=False)
        bscore = round(F.mean().item() * 100, 2)
        results[label] = {**rouge, "BERTScore-F1": bscore}

        del model
        torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"{'Metric':<20} {'Base':>16} {'Fine-tuned':>16} {'Delta':>8}")
    print("-" * 60)
    for metric in ["rouge1", "rouge2", "rougeL", "BERTScore-F1"]:
        b  = results["Base (zero-shot)"][metric]
        ft = results["Fine-tuned (+LoRA)"][metric]
        d  = ft - b
        print(f"{metric:<20} {b:>16.2f} {ft:>16.2f} {'+' if d>=0 else ''}{d:>7.2f}")
    print("=" * 60)

    with open("/runs/eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to /runs/eval_results.json")


if __name__ == "__main__":
    evaluate()
