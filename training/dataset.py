"""
Dataset preparation for meeting/dialogue summarization.

Sources (in priority order):
  1. knkarthick/highlightsum  : 31,108 dialogues (AMI + SAMSum + DialogSum combined)
                                fields: dialogue, summary — has train/val/test splits
  2. pszemraj/qmsum-cleaned   : 1,256 meeting examples
                                fields: input (query+transcript), output

We cap at 5000 training examples to keep Modal cost predictable (~$10-13).
Target loss: ~1.4-1.6 (vs 2.15 previously with 488 examples)
"""

import random
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer

MODEL_ID         = "Qwen/Qwen2.5-3B-Instruct"
MAX_INPUT_TOKENS = 1024
MAX_TOTAL_TOKENS = MAX_INPUT_TOKENS + 256 + 64
TRAIN_CAP        = 5000   # cap total training examples
RANDOM_SEED      = 42


def build_prompt(transcript: str, summary: str | None = None) -> str:
    system = (
        "You are an expert meeting summarizer. "
        "Given a meeting transcript or lecture excerpt, produce a concise, "
        "structured summary covering: key points discussed, decisions made, "
        "and action items if any."
    )
    prompt = (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\nSummarize the following transcript:\n\n"
        f"{transcript.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    if summary is not None:
        prompt += f"{summary.strip()}<|im_end|>"
    return prompt


def _filter_and_format(rows, tokenizer, source, t_key, s_key):
    examples, skipped = [], 0
    for row in rows:
        transcript = row.get(t_key, "") or ""
        summary    = row.get(s_key, "") or ""

        if not transcript.strip() or not summary.strip():
            skipped += 1
            continue

        t_tok = len(tokenizer.encode(transcript, add_special_tokens=False))
        if t_tok > MAX_INPUT_TOKENS:
            transcript = tokenizer.decode(
                tokenizer.encode(transcript, add_special_tokens=False)[:MAX_INPUT_TOKENS]
            )

        prompt = build_prompt(transcript, summary)
        if len(tokenizer.encode(prompt, add_special_tokens=False)) > MAX_TOTAL_TOKENS:
            skipped += 1
            continue

        examples.append({"text": prompt, "source": source})

    print(f"  [{source}] {len(examples)} kept, {skipped} skipped")
    return examples


def load_highlightsum(tokenizer, split: str = "train") -> list[dict]:
    """
    knkarthick/highlightsum — 31K dialogues (AMI+SAMSum+DialogSum).
    Fields: dialogue, summary. Has proper train/validation/test splits.
    """
    print(f"[HighlightSum] Loading {split}...")
    ds = load_dataset("knkarthick/highlightsum", split=split, trust_remote_code=True)
    return _filter_and_format(ds, tokenizer, "highlightsum", "dialogue", "summary")


def load_qmsum(tokenizer, split: str = "train") -> list[dict]:
    """pszemraj/qmsum-cleaned — meeting-specific examples."""
    print(f"[QMSum] Loading {split}...")
    ds = load_dataset("pszemraj/qmsum-cleaned", split=split, trust_remote_code=True)

    examples, skipped = [], 0
    for row in ds:
        raw   = row.get("input",  "") or ""
        summ  = row.get("output", "") or ""
        # strip query prefix
        transcript = raw.split("\n\n", 1)[1] if "\n\n" in raw else raw

        if not transcript.strip() or not summ.strip():
            skipped += 1
            continue

        t_tok = len(tokenizer.encode(transcript, add_special_tokens=False))
        if t_tok > MAX_INPUT_TOKENS:
            transcript = tokenizer.decode(
                tokenizer.encode(transcript, add_special_tokens=False)[:MAX_INPUT_TOKENS]
            )

        prompt = build_prompt(transcript, summ)
        if len(tokenizer.encode(prompt, add_special_tokens=False)) > MAX_TOTAL_TOKENS:
            skipped += 1
            continue

        examples.append({"text": prompt, "source": "qmsum"})

    print(f"  [qmsum] {len(examples)} kept, {skipped} skipped")
    return examples


def build_dataset(split: str = "train") -> Dataset:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    hs_examples    = load_highlightsum(tokenizer, split=split)
    qmsum_examples = load_qmsum(tokenizer,        split=split)

    all_examples = hs_examples + qmsum_examples
    random.seed(RANDOM_SEED)
    random.shuffle(all_examples)

    # Cap training size
    if split == "train" and len(all_examples) > TRAIN_CAP:
        all_examples = all_examples[:TRAIN_CAP]

    dataset = Dataset.from_list(all_examples)
    hs_n    = sum(1 for e in all_examples if e["source"] == "highlightsum")
    qm_n    = sum(1 for e in all_examples if e["source"] == "qmsum")
    print(f"\n[Dataset] Final {split} size: {len(dataset)}")
    print(f"  HighlightSum: {hs_n} | QMSum: {qm_n}")
    return dataset


if __name__ == "__main__":
    ds = build_dataset("train")
    print("\nSample prompt:\n")
    print(ds[0]["text"][:600])
    print("...")
