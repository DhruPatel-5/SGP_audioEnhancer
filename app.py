import gradio as gr
import torch
import torchaudio
from resemble_enhance.enhancer.inference import denoise, enhance

device = "cuda" if torch.cuda.is_available() else "cpu"

# =====================================
# 🎨 SOFT GLASSMORPHISM + DEMO STYLE UI
# =====================================
custom_css = """
body {
    background: radial-gradient(circle at center, #2d1b55 0%, #170f2e 60%, #0d0a17 100%) !important;
    background-attachment: fixed !important;
    color: #eaeaea !important;
}

/* Center the app, reduce overall height */
.gradio-container {
    max-width: 820px !important;
    margin: auto !important;
    padding-top: 10px !important;
}

/* True smooth glass */
.glass-card {
    background: rgba(255,255,255,0.08) !important;
    backdrop-filter: blur(20px) saturate(150%) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 18px !important;
    padding: 18px !important;
}

/* Softer gradient heading - readable, not flashy */
h1 {
    text-align:center !important;
    font-size: 3.2em !important;
    font-weight: 900 !important;
    background: linear-gradient(90deg, #77c8ff, #7dd3fc, #c084f5, #fdb7ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: 1px;
}

/* Subtitle tone */
.subtitle {
    text-align:center;
    color: #cfcbe8;
    margin-top: -12px;
    font-size: 1.15em;
}

/* Smaller upload box */
.gr-file-drop {
    background: rgba(255,255,255,0.10) !important;
    border: 1.5px dashed rgba(255,255,255,0.25) !important;
    border-radius: 14px !important;
    height: 210px !important;
}

/* Inputs container height fix */
.gradio-row > .gradio-column:first-child {
    min-width: 390px !important;
}

/* Button style */
.gr-button-primary {
    background: linear-gradient(90deg, #60a5fa, #3b82f6) !important;
    color: white !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    padding: 10px 20px !important;
    border: none !important;
}
.gr-button-primary:hover {
    opacity: 0.92;
}

.gr-button-secondary {
    background: rgba(255,255,255,0.15) !important;
    border-radius: 10px !important;
    color: white !important;
    border: none !important;
}

/* Audio players glass box */
audio {
    border-radius: 10px !important;
}
"""

# =====================
# 🧠 Enhancement Logic
# =====================
def _fn(path, solver, nfe, tau, denoising):
    if path is None: return None, None

    solver = solver.lower()
    nfe = int(nfe)
    lambd = 0.9 if denoising else 0.1

    dwav, sr = torchaudio.load(path)
    dwav = dwav.mean(dim=0)

    wav1, new_sr = denoise(dwav, sr, device)
    wav2, new_sr = enhance(dwav, sr, device, nfe=nfe, solver=solver, lambd=lambd, tau=tau)

    return (new_sr, wav1.cpu().numpy()), (new_sr, wav2.cpu().numpy())

# ======================
# 🎚️ GRADIO UI LAYOUT
# ======================
def main():
    with gr.Blocks(css=custom_css, theme=gr.themes.Base()) as demo:

        gr.Markdown("""
<h1>Smart Music Enhancer</h1>
<p class='subtitle'>Upload your audio — we enhance clarity & vibe</p>
""")

        with gr.Row(equal_height=True):

            # Left side
            with gr.Column(scale=1, elem_classes="glass-card"):
                input_audio = gr.Audio(type="filepath", label="Upload Audio")

                with gr.Accordion("Advanced Settings", open=False):
                    solver = gr.Dropdown(["Midpoint","RK4","Euler"], value="Midpoint", label="CFM Solver")
                    nfe = gr.Slider(1, 128, 64, step=1, label="NFE")
                    tau = gr.Slider(0, 1, 0.5, step=0.01, label="Temperature")
                    denoising = gr.Checkbox(False, label="Denoise First")

                with gr.Row():
                    clear_btn = gr.Button("Clear", variant="secondary")
                    submit_btn = gr.Button("Enhance", variant="primary")

            # Right side
            with gr.Column(scale=1):
                with gr.Group(elem_classes="glass-card"):
                    denoised_audio = gr.Audio(label="Denoised Output")
                with gr.Group(elem_classes="glass-card"):
                    enhanced_audio = gr.Audio(label="Enhanced Output")

        submit_btn.click(_fn, [input_audio, solver, nfe, tau, denoising], [denoised_audio, enhanced_audio])
        clear_btn.click(lambda: [None, None, None], None, [input_audio, denoised_audio, enhanced_audio])

    demo.launch()

if __name__ == "__main__":
    main()
