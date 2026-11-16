"""Demo stub. Replace `analyse` with the trained pipeline once a model exists."""
import gradio as gr


def analyse(root: str, chain: str) -> str:
    hops = [h.strip() for h in chain.split("\n---\n") if h.strip()]
    return f"Root + {len(hops)} hops received. Model not wired in yet."


gr.Interface(
    fn=analyse,
    inputs=[gr.Textbox(label="Root message", lines=4),
            gr.Textbox(label="Retellings (separate hops with a line containing ---)", lines=10)],
    outputs=gr.Textbox(label="Result"),
    title="Rumor Tracer",
).launch()
