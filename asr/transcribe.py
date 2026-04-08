"""
asr/transcribe.py — Whisper ASR wrapper.

Loads whisper-medium, transcribes audio, returns:
  - full transcript (str)
  - segments (list of dicts with start/end/text for chunking)

Memory: whisper-medium in fp16 ~ 1.5GB VRAM
"""

import torch
import whisper
from dataclasses import dataclass


@dataclass
class TranscriptSegment:
    start: float   # seconds
    end: float
    text: str


class ASRTranscriber:
    def __init__(self, model_size: str = "medium", device: str = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        print(f"[ASR] Loading whisper-{model_size} on {device}...")
        self.model = whisper.load_model(model_size, device=device)
        print(f"[ASR] Whisper ready.")

    def transcribe(self, audio_path: str) -> tuple[str, list[TranscriptSegment]]:
        """
        Transcribe audio file.
        Returns (full_transcript, segments).
        """
        print(f"[ASR] Transcribing: {audio_path}")
        result = self.model.transcribe(
            audio_path,
            verbose=False,
            language="en",
            task="transcribe",
            fp16=(self.device == "cuda"),
            condition_on_previous_text=True,   # better coherence across segments
        )

        segments = [
            TranscriptSegment(
                start=s["start"],
                end=s["end"],
                text=s["text"].strip(),
            )
            for s in result["segments"]
        ]

        full_transcript = " ".join(s.text for s in segments)
        print(f"[ASR] Done. {len(segments)} segments, ~{len(full_transcript.split())} words.")
        return full_transcript, segments

    def unload(self):
        """Free VRAM after transcription so summarizer has full budget."""
        del self.model
        if self.device == "cuda":
            torch.cuda.empty_cache()
        print("[ASR] Model unloaded.")


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "test.wav"
    asr = ASRTranscriber()
    transcript, segs = asr.transcribe(path)
    print(f"\nTranscript ({len(segs)} segments):\n")
    print(transcript[:500], "...")
