import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
import pytesseract
from PIL import Image

from models.llm_ensemble import predict_all_models
from xai.lime_wrapper import get_lime_outputs
from xai.shap_explainer import get_shap_outputs


# -------------------------------
# OCR FUNCTION
# -------------------------------
def extract_text_from_image(img):
    if img is None:
        return ""
    return pytesseract.image_to_string(img)


# -------------------------------
# LIME BAR CHART
# -------------------------------
def plot_lime_bar_chart(lime_list):

    words = [item[0] for item in lime_list]
    scores = [item[1] for item in lime_list]

    colors = ["red" if score > 0 else "green" for score in scores]

    fig = plt.figure(figsize=(6, 4))
    plt.barh(words, scores, color=colors)

    plt.xlabel("Importance Score")
    plt.title("LIME Feature Importance")
    plt.axvline(x=0)
    plt.tight_layout()

    return fig


# -------------------------------
# MAIN ANALYSIS FUNCTION
# -------------------------------
def analyze_input(input_text, input_url, input_image):

    final_text = ""

    # ---- OCR ----
    if input_image is not None:
        ocr_text = extract_text_from_image(input_image)
        final_text += ocr_text + " "

    # ---- Text ----
    if input_text:
        final_text += input_text + " "

    # ---- URL ----
    if input_url:
        final_text += input_url

    if final_text.strip() == "":
        return "Please provide text, URL, or image.", None, None, None

    # ---- Model Prediction ----
    probs = predict_all_models(final_text)
    avg_prob = float(np.mean(probs))

    label = "🚨 Phishing" if avg_prob > 0.5 else "✅ Not Phishing"

    summary = f"""
### 🔎 Prediction Result

**Label:** {label}  
**Phishing Probability:** {avg_prob:.4f}
"""

    # ---- LIME ----
    lime_html, lime_list = get_lime_outputs(final_text)
    lime_plot = plot_lime_bar_chart(lime_list)

    # ---- SHAP ----
    shap_plot = get_shap_outputs(final_text)

    return summary, lime_html, lime_plot, shap_plot


# -------------------------------
# GRADIO UI
# -------------------------------
with gr.Blocks(theme=gr.themes.Soft()) as iface:

    gr.Markdown(
        "<div style='text-align:center; font-size:32px; font-weight:700;'>🛡️ AI-Based Phishing Detection System</div>"
    )

    gr.Markdown(
        "<div style='text-align:center; font-size:20px;'>Multimodal Ensemble using Small Language Models with LIME & SHAP Explainability</div><br>"
    )

    # -------- Inputs --------
    with gr.Row():
        input_text = gr.Textbox(
            lines=4,
            placeholder="Paste SMS or Email text...",
            label="📩 Text Input"
        )

        input_url = gr.Textbox(
            lines=4,
            placeholder="Paste URL here...",
            label="🌐 URL Input"
        )

    input_image = gr.Image(
        type="pil",
        label="🖼️ Upload Screenshot (Optional)"
    )

    analyze_btn = gr.Button("🚀 Analyze", variant="primary")

    # -------- Outputs --------
    output_summary = gr.Markdown()
    output_lime_html = gr.HTML()

    with gr.Row():
        output_lime_plot = gr.Plot(label="🖍️ LIME Explanation")
        output_shap_plot = gr.Image(label="🔍 SHAP Explanation")

    analyze_btn.click(
        analyze_input,
        inputs=[input_text, input_url, input_image],
        outputs=[
            output_summary,
            output_lime_html,
            output_lime_plot,
            output_shap_plot
        ]
    )


# -------------------------------
# LAUNCH (NO share=True)
# -------------------------------
if __name__ == "__main__":
    iface.launch()
