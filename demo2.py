import gradio as gr
from pathlib import Path

# Preloaded demo content from your CLI run
DEFAULT_OUTPUT = """**Key Points:**
The team introduced themselves and outlined the objectives of the remote control design project, aiming to create an innovative, trendy, and user-friendly device. They agreed to start with individual designs and hold feedback sessions. The group also discussed the pricing strategy, estimating a sale price of 25 euros per unit, with a target revenue of 50 million euros from 50% of the selling price. They considered regional variations in consumer spending power and designed for different markets. Additionally, they explored adding advanced features like multiple device functions, reduced remotes, and improved aesthetics, but prioritized maintaining simplicity and user-friendliness.

**Decisions Made:**
- Individual designs will be created by each member.
- Feedback sessions will follow.
- Pricing strategy aims for a sale price of 25 euros per unit, targeting 50 million euros in revenue.
- Advanced features will be included, such as multiple device functions, reduced remotes, and improved aesthetics.
- Focus remains on user interface and marketing.
- Functional design will be led by the industrial designer, while the marketing executive will handle market needs and requirements.

**Action Items:**
- Continue with individual designs.
- Schedule feedback sessions.
- Finalize the functional design phase."""

DEFAULT_DETAILS = """PER-CHUNK SUMMARIES:
------------------------------------------------------------

[Chunk 1]
The team introduces themselves during a kickoff meeting for a new remote control design project. The group outlines the project's goals: creating an original, trendy, and user-friendly device.
They discuss the design phases and initial tasks, including drawing a favorite animal and its traits using a whiteboard.

[Chunk 2]
The team discusses pricing and international sales strategy for a remote control, including the 25 euro price point and regional market differences.

[Chunk 3]
The team explores advanced remote functionality such as multi-device control, touch interfaces, whistles/beeps, and improved aesthetics while keeping simplicity.

[Chunk 4]
The team finalizes next steps for functional design, user interface planning, and marketing requirements."""


def run_demo(audio_file, transcript_text):
    """
    Temporary UI stub.
    Later replace this with your actual pipeline call.
    For now it always returns the saved CLI output.
    """
    details = DEFAULT_DETAILS
    return DEFAULT_OUTPUT, details


custom_css = """
body, .gradio-container {
    background: #0b0b0f !important;
    color: white !important;
}
footer {visibility: hidden;}
"""

with gr.Blocks(theme=gr.themes.Soft(), css=custom_css, title="Speech Summarizer") as demo:
    gr.Markdown("""
# Speech-to-Summary Pipeline
**ASR (Whisper) → Chunker → QLoRA Fine-tuned Qwen2.5-3B → Summary**

Temporary Gradio UI for demoing CLI pipeline output.
""")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("## Input")
            audio = gr.Audio(label="Audio File (mp3, wav, m4a...)", type="filepath")
            gr.Markdown("**— or —**")
            transcript = gr.Textbox(
                label="Paste Transcript",
                placeholder="Paste raw transcript text here...",
                lines=8,
            )
            run_btn = gr.Button("Summarize", variant="primary")

        with gr.Column(scale=2):
            gr.Markdown("## Output")
            output = gr.Textbox(
                label="Final Summary / Raw Output",
                value=DEFAULT_OUTPUT,
                lines=28,
                max_lines=40,
            )
            details = gr.Textbox(label="Details (Chunk-wise Output)", value=DEFAULT_DETAILS, lines=18)

    run_btn.click(
        fn=run_demo,
        inputs=[audio, transcript],
        outputs=[output, details],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
