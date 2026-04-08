"""
demo.py — Gradio UI that runs the pipeline via modal run subprocess.

Usage:
  python demo.py
  python demo.py --share
"""

import argparse
import subprocess
import tempfile
import os
import sys
import gradio as gr


# Find modal executable in the same venv as this script
MODAL_BIN = os.path.join(os.path.dirname(sys.executable), "modal")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def process(audio_file, transcript_text, mode, whisper_size, adapter_repo):
    if audio_file is None and not transcript_text.strip():
        return "Please upload an audio file or paste a transcript.", "", ""

    tmp_path = None
    try:
        if audio_file:
            cmd = [
                MODAL_BIN, "run", "modal_pipeline.py",
                "--audio", audio_file,
                "--mode", mode.lower(),
                "--whisper", whisper_size,
                "--adapter", adapter_repo,
            ]
        else:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
                f.write(transcript_text.strip())
                tmp_path = f.name
            cmd = [
                MODAL_BIN, "run", "modal_pipeline.py",
                "--transcript", tmp_path,
                "--mode", mode.lower(),
                "--adapter", adapter_repo,
            ]

        print(f"[Demo] Running: {' '.join(cmd)}")
        print(f"[Demo] Working dir: {SCRIPT_DIR}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=SCRIPT_DIR,
            timeout=600,
        )

        if tmp_path:
            os.unlink(tmp_path)

        output = result.stdout + "\n" + result.stderr
        print(f"[Demo] Return code: {result.returncode}")
        print(f"[Demo] Output:\n{output[:500]}")

        if result.returncode != 0:
            return f"Modal error (code {result.returncode}):\n{output}", "", ""

        # Parse output
        transcript_out = ""
        final_summary  = output  # fallback: show everything

        if "TRANSCRIPT" in output:
            try:
                t_start = output.index("TRANSCRIPT\n") + len("TRANSCRIPT\n") + 61
                t_end   = output.index("====", t_start)
                transcript_out = output[t_start:t_end].strip()
            except ValueError:
                pass

        if "FINAL SUMMARY:" in output:
            try:
                s_start = output.index("FINAL SUMMARY:\n") + len("FINAL SUMMARY:\n") + 61
                final_summary = output[s_start:].strip()
                if "====" in final_summary:
                    final_summary = final_summary[:final_summary.index("====")].strip()
            except ValueError:
                pass

        return transcript_out, "", final_summary

    except subprocess.TimeoutExpired:
        return "Timed out after 10 minutes.", "", ""
    except Exception as e:
        import traceback
        return f"Error: {str(e)}\n\n{traceback.format_exc()}", "", ""


def build_ui():
    with gr.Blocks(title="Speech Summarizer") as demo:
        gr.Markdown(f"""
        # Speech-to-Summary Pipeline
        **ASR (Whisper) → Chunker → QLoRA Fine-tuned Qwen2.5-3B → Summary**

        Runs on Modal GPU (~60-90s). Modal bin: `{MODAL_BIN}`
        """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Input")
                audio_input = gr.Audio(
                    label="Audio File (mp3, wav, m4a...)",
                    type="filepath",
                )
                gr.Markdown("**— or —**")
                text_input = gr.Textbox(
                    label="Paste Transcript",
                    placeholder="Paste raw transcript text here...",
                    lines=6,
                )
                with gr.Accordion("Settings", open=False):
                    mode_input = gr.Radio(
                        choices=["Meeting", "Lecture"],
                        value="Meeting",
                        label="Content Type",
                    )
                    whisper_input = gr.Dropdown(
                        choices=["tiny", "base", "small", "medium", "large"],
                        value="medium",
                        label="Whisper Model Size",
                    )
                    adapter_input = gr.Textbox(
                        label="HF Adapter Repo",
                        value="AdityaSR57/qwen-meeting-summarizer",
                    )
                run_btn = gr.Button("Summarize", variant="primary")

            with gr.Column(scale=2):
                gr.Markdown("### Output")
                final_output = gr.Textbox(label="Final Summary / Raw Output", lines=15)
                with gr.Accordion("Details", open=False):
                    transcript_output = gr.Textbox(label="Full Transcript", lines=8)
                    chunks_output = gr.Textbox(label="Per-Chunk Summaries", lines=8)

        run_btn.click(
            fn=process,
            inputs=[audio_input, text_input, mode_input, whisper_input, adapter_input],
            outputs=[transcript_output, chunks_output, final_output],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    print(f"Modal binary: {MODAL_BIN}")
    print(f"Modal exists: {os.path.exists(MODAL_BIN)}")

    ui = build_ui()
    ui.launch(share=args.share, server_port=args.port)