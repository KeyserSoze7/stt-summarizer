"""
modal_pipeline.py — Run the full speech-to-summary pipeline on Modal GPU.

Usage:
  # From a text transcript file
  modal run modal_pipeline.py --transcript /path/to/transcript.txt

  # From a raw string (wrap in quotes)
  modal run modal_pipeline.py --text "PM: Let's start the meeting..."

  # From an audio file
  modal run modal_pipeline.py --audio /path/to/meeting.mp3

  # Change mode (meeting/lecture) or adapter
  modal run modal_pipeline.py --transcript notes.txt --mode lecture
"""

import modal
import os
import sys

# ── Image ────────────────────────────────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")          # required by Whisper for audio decoding
    .pip_install([
        "torch==2.4.0",
        "transformers==4.46.3",
        "peft==0.13.2",
        "accelerate==1.1.1",
        "bitsandbytes==0.44.1",
        "huggingface_hub",
        "sentencepiece",
        "openai-whisper",
        "nltk",
    ])
    .run_commands(
        "python -c \"import nltk; nltk.download('punkt'); nltk.download('punkt_tab')\""
    )
    .add_local_file("asr/transcribe.py",      "/root/asr/transcribe.py")
    .add_local_file("asr/__init__.py",         "/root/asr/__init__.py")
    .add_local_file("summarizer/chunker.py",   "/root/summarizer/chunker.py")
    .add_local_file("summarizer/inference.py", "/root/summarizer/inference.py")
    .add_local_file("summarizer/__init__.py",  "/root/summarizer/__init__.py")
    .add_local_file("pipeline.py",             "/root/pipeline.py")
)

app = modal.App("speech-summarizer-pipeline", image=image)


# ── Core pipeline function ────────────────────────────────────────────────────
@app.function(
    gpu="T4",                   # T4 is sufficient for inference, cheaper than A10G
    timeout=60 * 30,            # 30 min ceiling
    memory=16384,
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_pipeline_remote(
    text: str | None        = None,
    audio_bytes: bytes | None = None,
    audio_ext: str          = "mp3",
    mode: str               = "meeting",
    whisper_size: str       = "medium",
    adapter_repo: str       = "AdityaSR57/qwen-meeting-summarizer",
) -> dict:
    import sys
    import os
    import tempfile
    sys.path.insert(0, "/root")

    from pipeline import run_pipeline

    if audio_bytes:
        # Write audio bytes to a temp file so Whisper can read it
        with tempfile.NamedTemporaryFile(suffix=f".{audio_ext}", delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name
        result = run_pipeline(
            audio_path   = tmp_path,
            mode         = mode,
            whisper_size = whisper_size,
            adapter_repo = adapter_repo,
        )
        os.unlink(tmp_path)
    elif text:
        result = run_pipeline(
            text         = text,
            mode         = mode,
            adapter_repo = adapter_repo,
        )
    else:
        raise ValueError("Provide either text or audio_bytes.")

    return {
        "final_summary":    result["final_summary"],
        "chunk_summaries":  result["chunk_summaries"],
        "transcript":       result.get("transcript", ""),
        "num_chunks":       result["num_chunks"],
        "time_seconds":     result["total_time_seconds"],
    }


# ── Local entrypoint ──────────────────────────────────────────────────────────
@app.local_entrypoint()
def main(
    transcript: str = "",   # path to a .txt transcript file
    text: str       = "",   # raw transcript string
    audio: str      = "",   # path to audio file
    mode: str       = "meeting",
    whisper: str    = "medium",
    adapter: str    = "AdityaSR57/qwen-meeting-summarizer",
):
    if not transcript and not text and not audio:
        print("ERROR: Provide one of --transcript, --text, or --audio")
        print("Examples:")
        print("  modal run modal_pipeline.py --transcript meeting.txt")
        print("  modal run modal_pipeline.py --audio meeting.mp3")
        sys.exit(1)

    # ── Resolve input ──
    if transcript:
        with open(transcript) as f:
            input_text = f.read()
        print(f"Loaded transcript: {transcript} ({len(input_text.split())} words)")
        result = run_pipeline_remote.remote(
            text    = input_text,
            mode    = mode,
            adapter_repo = adapter,
        )

    elif text:
        print(f"Using provided text ({len(text.split())} words)")
        result = run_pipeline_remote.remote(
            text    = text,
            mode    = mode,
            adapter_repo = adapter,
        )

    elif audio:
        ext = audio.rsplit(".", 1)[-1].lower()
        with open(audio, "rb") as f:
            audio_bytes = f.read()
        print(f"Loaded audio: {audio} ({len(audio_bytes)/1024/1024:.1f} MB)")
        result = run_pipeline_remote.remote(
            audio_bytes  = audio_bytes,
            audio_ext    = ext,
            mode         = mode,
            whisper_size = whisper,
            adapter_repo = adapter,
        )

    # ── Print results ──
    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETE — {result['num_chunks']} chunks, "
          f"{result['time_seconds']:.0f}s")
    print("=" * 60)

    if result["num_chunks"] > 1:
        print("\nPER-CHUNK SUMMARIES:")
        print("-" * 60)
        for i, s in enumerate(result["chunk_summaries"]):
            print(f"\n[Chunk {i+1}]\n{s}")

    print("\nFINAL SUMMARY:")
    print("-" * 60)
    print(result["final_summary"])
    print("=" * 60)
