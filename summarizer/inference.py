"""
summarizer/inference.py — Loads Qwen2.5-3B + LoRA adapter, runs summarization.

Memory budget on RTX 3060 6GB:
  Whisper-medium (unloaded before this): 0GB
  Qwen2.5-3B in 4-bit:                ~2.2GB
  LoRA adapter:                        ~50MB
  Activations + KV cache:             ~1.5GB
  Total:                              ~3.8GB  (safe under 6GB)
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from summarizer.chunker import TranscriptChunk


DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_ADAPTER    = "AdityaSR57/qwen-meeting-summarizer"

SYSTEM_PROMPT = (
    "You are an expert meeting summarizer. "
    "Given a meeting transcript or lecture excerpt, produce a concise, "
    "structured summary covering: key points discussed, decisions made, "
    "and action items if any."
)

CHUNK_SYSTEM_PROMPT = (
    "You are an expert meeting summarizer. "
    "Summarize the following transcript excerpt concisely. "
    "Focus on key points and decisions. Be brief."
)


class SummarizationInference:
    def __init__(
        self,
        base_model: str = DEFAULT_BASE_MODEL,
        adapter_repo: str = DEFAULT_ADAPTER,
        merge_adapter: bool = True,
    ):
        # ── Hard CUDA check ──────────────────────────────────────────────────
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA not available. This pipeline requires a GPU.\n"
                "If running locally without GPU, use modal_pipeline.py instead:\n"
                "  modal run modal_pipeline.py --transcript your_file.txt"
            )

        self.device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[Summarizer] GPU: {gpu_name} ({vram_gb:.1f}GB VRAM)")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit              = True,
            bnb_4bit_use_double_quant = True,
            bnb_4bit_quant_type       = "nf4",
            bnb_4bit_compute_dtype    = torch.float16,
        )

        print(f"[Summarizer] Loading base model: {base_model}")
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config = bnb_config,
            device_map          = "cuda:0",   # explicit — no silent CPU fallback
            trust_remote_code   = True,
            torch_dtype         = torch.float16,
        )

        print(f"[Summarizer] Loading LoRA adapter: {adapter_repo}")
        self.model = PeftModel.from_pretrained(self.model, adapter_repo)

        if merge_adapter:
            print("[Summarizer] Merging adapter weights...")
            self.model = self.model.merge_and_unload()

        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(adapter_repo, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        used_vram = torch.cuda.memory_allocated(0) / 1e9
        print(f"[Summarizer] Ready. VRAM used: {used_vram:.2f}GB / {vram_gb:.1f}GB")

    def _build_prompt(self, text: str, system: str) -> str:
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\nSummarize the following transcript:\n\n"
            f"{text.strip()}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    def _generate(self, prompt: str, max_new_tokens: int = 300) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors = "pt",
            truncation     = True,
            max_length     = 1100,
        ).to("cuda")

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens     = max_new_tokens,
                do_sample          = False,
                temperature        = 1.0,
                repetition_penalty = 1.1,
                pad_token_id       = self.tokenizer.eos_token_id,
                eos_token_id       = self.tokenizer.eos_token_id,
            )

        input_len  = inputs["input_ids"].shape[1]
        new_tokens = output_ids[0][input_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def summarize_chunk(self, chunk: TranscriptChunk) -> str:
        prompt = self._build_prompt(chunk.text, CHUNK_SYSTEM_PROMPT)
        return self._generate(prompt, max_new_tokens=200)

    def summarize_chunks(self, chunks: list[TranscriptChunk]) -> list[str]:
        summaries = []
        for i, chunk in enumerate(chunks):
            print(f"[Summarizer] Chunk {i+1}/{len(chunks)}...")
            summaries.append(self.summarize_chunk(chunk))
        return summaries

    def aggregate(self, chunk_summaries: list[str], mode: str = "meeting") -> str:
        combined = "\n\n".join(
            f"[Part {i+1}]: {s}" for i, s in enumerate(chunk_summaries)
        )

        if mode == "lecture":
            instruction = (
                "Below are summaries of sequential parts of a lecture. "
                "Combine them into a single coherent summary with these sections:\n"
                "**Main Topic:**\n**Key Concepts:**\n**Important Details:**\n\n"
                f"{combined}"
            )
        else:
            instruction = (
                "Below are summaries of sequential parts of a meeting. "
                "Combine them into a single coherent summary with these sections:\n"
                "**Key Points:**\n**Decisions Made:**\n**Action Items:**\n\n"
                f"{combined}"
            )

        prompt = self._build_prompt(instruction, SYSTEM_PROMPT)
        print("[Summarizer] Aggregating into final summary...")
        return self._generate(prompt, max_new_tokens=400)

    def unload(self):
        del self.model
        torch.cuda.empty_cache()
        print("[Summarizer] Model unloaded.")