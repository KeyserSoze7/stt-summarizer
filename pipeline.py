"""
pipeline.py — End-to-end speech-to-summary pipeline.

Flow:
  Audio → Whisper ASR → Chunker → Qwen+LoRA (per chunk) → Aggregator → Summary

Designed for RTX 3060 6GB:
  - Whisper is loaded, transcribes, then UNLOADED before summarizer loads
  - This sequential loading keeps peak VRAM under 3GB at any point

Usage:
  python pipeline.py audio.mp3
  python pipeline.py audio.mp3 --mode lecture
  python pipeline.py --text transcript.txt
"""

import argparse
import time
from pathlib import Path

from asr.transcribe import ASRTranscriber
from summarizer.chunker import chunk_transcript
from summarizer.inference import SummarizationInference


def run_pipeline(
    audio_path: str | None = None,
    text: str | None = None,
    mode: str = "meeting",
    whisper_size: str = "medium",
    adapter_repo: str = "AdityaSR57/qwen-meeting-summarizer",
    verbose: bool = True,
) -> dict:
    """
    Run the full pipeline.

    Args:
        audio_path: path to audio file (mp3, wav, m4a, etc.)
        text: raw transcript text (skip ASR if provided)
        mode: 'meeting' or 'lecture' — affects aggregation prompt
        whisper_size: whisper model size (tiny/base/small/medium/large)
        adapter_repo: HuggingFace repo for the LoRA adapter
        verbose: print timing info

    Returns:
        dict with keys: transcript, chunks, chunk_summaries, final_summary
    """
    t0 = time.time()
    result = {}

    # ── Step 1: ASR ──────────────────────────────────────────────────────────
    if audio_path:
        asr = ASRTranscriber(model_size=whisper_size)
        transcript, segments = asr.transcribe(audio_path)
        result["transcript"] = transcript

        # IMPORTANT: unload Whisper before loading Qwen
        # This frees ~1.5GB VRAM for the summarizer
        asr.unload()
        del asr

    elif text:
        transcript = text
        segments = None
        result["transcript"] = transcript
    else:
        raise ValueError("Provide either audio_path or text.")

    t1 = time.time()
    if verbose:
        print(f"\n[Pipeline] ASR done in {t1-t0:.1f}s")
        print("\n" + "=" * 60)
        print("TRANSCRIPT")
        print("=" * 60)
        print(transcript)
        print("=" * 60 + "\n")

    # ── Step 2: Chunk ─────────────────────────────────────────────────────────
    chunks = chunk_transcript(
        segments = segments if audio_path else None,
        text     = transcript if not audio_path else None,
    )
    result["chunks"] = chunks
    result["num_chunks"] = len(chunks)

    t2 = time.time()
    if verbose:
        print(f"[Pipeline] Chunking done in {t2-t1:.1f}s → {len(chunks)} chunks")

    # ── Step 3: Summarize each chunk ──────────────────────────────────────────
    summarizer = SummarizationInference(adapter_repo=adapter_repo)
    chunk_summaries = summarizer.summarize_chunks(chunks)
    result["chunk_summaries"] = chunk_summaries

    t3 = time.time()
    if verbose:
        print(f"[Pipeline] Chunk summarization done in {t3-t2:.1f}s")

    # ── Step 4: Aggregate ─────────────────────────────────────────────────────
    if len(chunk_summaries) == 1:
        # Single chunk — no need to aggregate, just return directly
        final_summary = chunk_summaries[0]
    else:
        final_summary = summarizer.aggregate(chunk_summaries, mode=mode)

    result["final_summary"] = final_summary
    summarizer.unload()

    t4 = time.time()
    total = t4 - t0
    if verbose:
        print(f"[Pipeline] Aggregation done in {t4-t3:.1f}s")
        print(f"[Pipeline] Total time: {total:.1f}s ({total/60:.1f} min)\n")
        print("=" * 60)
        print("FINAL SUMMARY")
        print("=" * 60)
        print(final_summary)
        print("=" * 60)

    result["total_time_seconds"] = total
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speech-to-Summary Pipeline")
    parser.add_argument("audio",        nargs="?", help="Path to audio file")
    parser.add_argument("--text",       help="Path to raw transcript text file instead of audio")
    parser.add_argument("--mode",       default="meeting", choices=["meeting", "lecture"])
    parser.add_argument("--whisper",    default="medium", help="Whisper model size")
    parser.add_argument("--adapter",    default="AdityaSR57/qwen-meeting-summarizer")
    args = parser.parse_args()

    if args.text:
        with open(args.text) as f:
            text_input = f.read()
        run_pipeline(text=text_input, mode=args.mode, adapter_repo=args.adapter)
    elif args.audio:
        run_pipeline(audio_path=args.audio, mode=args.mode,
                     whisper_size=args.whisper, adapter_repo=args.adapter)
    else:
        parser.print_help()