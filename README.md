# Speech-to-Summary Pipeline — Fine-tuning Setup

## What this does
QLoRA fine-tunes `Qwen2.5-3B-Instruct` on AMI + QMSum meeting datasets,
then pushes the LoRA adapter to your HuggingFace Hub repo.
Training runs on Modal's A10G GPU (~$10-13 total).

---

## 1. Local Setup

```bash
# Clone / enter project
cd speech-summarizer

# Create venv
python -m venv venv && source venv/bin/activate

# Install deps
pip install -r requirements.txt
```

---

## 2. Accounts & Tokens

**HuggingFace:**
- Go to https://huggingface.co/settings/tokens → create a token with `write` access
- Create an empty model repo at https://huggingface.co/new (e.g. `yourname/qwen-meeting-summarizer`)

**Modal:**
- Install: `pip install modal`
- Link account: `modal setup`   (opens browser, one-time)
- Verify: `modal profile current`

---

## 3. Create Modal Secret (one-time)

```bash
modal secret create hf-secret \
  HF_TOKEN=hf_your_token_here \
  HF_REPO_ID=yourname/qwen-meeting-summarizer
```

Verify: `modal secret list` — should show `hf-secret`

---

## 4. Sanity Check Dataset Locally (no GPU)

```bash
cd speech-summarizer
python training/dataset.py
```

Expected output:
```
[AMI] Loading train split...
[AMI] 130 examples kept, 8 skipped
[QMSum] Loading train split...
[QMSum] 862 examples kept, 21 skipped
[Dataset] Final train size: 853 examples
  AMI: 86 | QMSum: 767

Sample prompt:
<|im_start|>system
You are an expert meeting summarizer...
```

---

## 5. Trial Run (~$1.50, ~15 min)

**Always do this first before the full run.**

```bash
modal run training/modal_app.py::trial_run
```

Check for:
- ✅ Loss going down (should drop from ~2.5 → ~1.5 in 500 steps)
- ✅ No OOM errors
- ✅ HF push works

---

## 6. Full Training Run (~$10-13, ~2-2.5 hrs)

```bash
modal run training/modal_app.py
```

Watch the logs — you'll see training loss logged every 25 steps.

When done, your adapter will be at:
`https://huggingface.co/yourname/qwen-meeting-summarizer`

---

## 7. Evaluation (~$1.50, ~20 min)

```bash
modal run training/modal_app.py::run_eval
```

Expected output:
```
EVALUATION RESULTS
============================================================
Metric               Base (zero-shot)    Fine-tuned (+LoRA)
------------------------------------------------------------
rouge1                          28.40                35.10  (+6.70)
rouge2                          10.20                16.80  (+6.60)
rougeL                          22.30                28.90  (+6.60)
BERTScore-F1                    84.10                87.20  (+3.10)
============================================================
```

---

## Loading the Adapter Locally (inference)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16),
    device_map="auto",
)
model = PeftModel.from_pretrained(base, "yourname/qwen-meeting-summarizer")
tokenizer = AutoTokenizer.from_pretrained("yourname/qwen-meeting-summarizer")
```

---

## Budget Tracker

| Step              | Est. Cost |
|-------------------|-----------|
| Trial run         | ~$1.50    |
| Full training     | ~$10-13   |
| Eval              | ~$1.50    |
| Buffer            | ~$5.00    |
| **Total**         | **~$18-21** |
