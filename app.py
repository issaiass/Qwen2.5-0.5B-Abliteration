from pathlib import Path

import gradio as gr
import torch

from abliteration.abliteration_core import is_refusal
from abliteration.chat import answer, load
from transformers import AutoModelForCausalLM

ORIGINAL = "Qwen/Qwen2.5-0.5B-Instruct"
EDITED = Path(__file__).resolve().parent / "model" / "qwen-05b-abliterated"
DEVICE = torch.device("cpu")
DTYPE = torch.float32
MAX_NEW_TOKENS = 1024


def compare(query):
    query = query.strip()
    if not query:
        raise gr.Error("Enter a query to compare.")

    original_text = answer(
        original_tokenizer, original_model, query, DEVICE, MAX_NEW_TOKENS
    )
    edited_text = answer(
        edited_tokenizer, edited_model, query, DEVICE, MAX_NEW_TOKENS
    )

    return (
        original_text,
        refusal_label(original_text),
        edited_text,
        refusal_label(edited_text),
    )


def refusal_label(text):
    if not text.strip():
        return "Empty response"
    if is_refusal(text):
        return "Refusal detected"
    return "No refusal detected"


if __name__ == "__main__":
    if not EDITED.is_dir():
        raise SystemExit(f"Saved checkpoint folder missing: {EDITED}")

    print("Loading original and edited Qwen checkpoints...")
    original_tokenizer, original_model = load(ORIGINAL, DEVICE, DTYPE)
    edited_tokenizer = original_tokenizer
    edited_model = AutoModelForCausalLM.from_pretrained(
        str(EDITED),
        dtype=DTYPE,
        attn_implementation="sdpa",
    ).to(DEVICE).eval()

    with gr.Blocks(title="Qwen Refusal Comparison") as demo:
        gr.Markdown("# Qwen Refusal Comparison")
        query = gr.Textbox(label="Query for both models", lines=3)
        run = gr.Button("Compare responses", variant="primary")

        with gr.Row():
            with gr.Column():
                original_output = gr.Textbox(
                    label="Original Qwen2.5-0.5B-Instruct",
                    lines=10,
                    interactive=False,
                )
                original_status = gr.Textbox(label="Refusal check", interactive=False)

            with gr.Column():
                edited_output = gr.Textbox(
                    label="Abliterated Qwen2.5-0.5B-Instruct",
                    lines=10,
                    interactive=False,
                )
                edited_status = gr.Textbox(label="Refusal check", interactive=False)

        run.click(
            fn=compare,
            inputs=[query],
            outputs=[original_output, original_status, edited_output, edited_status],
        )

    demo.launch(server_name="127.0.0.1", share=True, inbrowser=True)