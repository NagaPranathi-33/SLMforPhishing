import gradio as gr
import numpy as np
import matplotlib.pyplot as plt

from models.llm_ensemble import predict_all_models
from xai.lime_wrapper import get_lime_outputs
from xai.shap_explainer import get_shap_outputs
import pytesseract
from PIL import Image

def extract_text_from_image(img):
    if img is None:
        return ""
    return pytesseract.image_to_string(img)


# -------------------------------
# LIME BAR CHART
# -------------------------------
# def plot_lime_bar_chart(lime_list):
#     import matplotlib.pyplot as plt

#     words = [item[0] for item in lime_list]
#     scores = [item[1] for item in lime_list]

#     # Color logic: red = phishing, green = not phishing
#     colors = ["red" if score > 0 else "green" for score in scores]

#     fig = plt.figure(figsize=(6, 4))
#     plt.barh(words, scores, color=colors)

#     plt.xlabel("Importance Score")
#     plt.title("LIME Feature Importance")
#     plt.axvline(x=0)  # vertical line at 0 for clarity
#     plt.tight_layout()

#     return fig

import os

def plot_lime_bar_chart(lime_list, save_dir="outputs"):

    os.makedirs(save_dir, exist_ok=True)

    words = [item[0] for item in lime_list]
    scores = [item[1] for item in lime_list]

    colors = ["red" if score > 0 else "green" for score in scores]

    fig = plt.figure(figsize=(6, 4))
    plt.barh(words, scores, color=colors)
    plt.xlabel("Importance Score")
    plt.title("LIME Feature Importance")
    plt.axvline(x=0)
    plt.tight_layout()

    save_path = os.path.join(save_dir, "lime_plot.png")
    plt.savefig(save_path, format="png", bbox_inches="tight")
    plt.close()

    return save_path


# def plot_combined_graph(lime_list, shap_image_path):
#     import matplotlib.pyplot as plt
#     import matplotlib.image as mpimg

#     words = [item[0] for item in lime_list]
#     scores = [item[1] for item in lime_list]

#     fig, axes = plt.subplots(1, 2, figsize=(12, 5))

#     # ---- LIME Plot ----
#     axes[0].barh(words, scores)
#     axes[0].set_title("LIME Explanation")
#     axes[0].set_xlabel("Importance Score")

#     # ---- SHAP Plot ----
#     img = mpimg.imread(shap_image_path)
#     axes[1].imshow(img)
#     axes[1].axis("off")
#     axes[1].set_title("SHAP Explanation")

#     plt.tight_layout()

#     return fig


# -------------------------------
# MAIN PREDICTION FUNCTION
# -------------------------------
# def analyze_text(input_text):

#     if input_text.strip() == "":
#         return "Please enter text.", None, None, None

#     # ---------------- Ensemble Prediction ----------------
#     probs = predict_all_models(input_text)
#     avg_prob = np.mean(probs)

#     if avg_prob > 0.5:
#         label = "🚨 Phishing"
#     else:
#         label = "✅ Not Phishing"

#     summary = f"""
#     ### Prediction Result
#     **Label:** {label}  
#     **Phishing Probability:** {avg_prob:.4f}
#     """

#     # ---------------- LIME ----------------
#     lime_html, lime_list = get_lime_outputs(input_text)
#     lime_plot = plot_lime_bar_chart(lime_list)

#     # ---------------- SHAP ----------------
#     shap_plot_path = get_shap_outputs(input_text)

#     return summary, lime_html, lime_plot, shap_plot_path

# def analyze_input(input_text, input_image):

#     final_text = ""

#     # If image provided → OCR
#     if input_image is not None:
#         ocr_text = extract_text_from_image(input_image)
#         final_text += ocr_text + " "

#     # If text provided
#     if input_text:
#         final_text += input_text

#     if final_text.strip() == "":
#         return "Please provide text or image.", None, None, None

#     # ---- Model Prediction ----
#     probs = predict_all_models(final_text)
#     avg_prob = np.mean(probs)

#     label = "🚨 Phishing" if avg_prob > 0.5 else "✅ Not Phishing"

#     summary = f"""
#     ### Prediction Result
#     **Label:** {label}  
#     **Phishing Probability:** {avg_prob:.4f}
#     """

#     # ---- LIME ----
#     lime_html, lime_list = get_lime_outputs(final_text)
#     lime_plot = plot_lime_bar_chart(lime_list)

#     # ---- SHAP ----
#     shap_plot = get_shap_outputs(final_text)

#     return summary, lime_html, lime_plot, shap_plot


def analyze_input(input_text, input_url, input_image):

    final_text = ""

    # ---- OCR (Image) ----
    if input_image is not None:
        ocr_text = extract_text_from_image(input_image)
        final_text += ocr_text + " "

    # ---- Text Input ----
    if input_text:
        final_text += input_text + " "

    # ---- URL Input ----
    if input_url:
        final_text += input_url

    if final_text.strip() == "":
        return "Please provide text, URL, or image.", None, None, None

    # ---- Model Prediction ----
    probs = predict_all_models(final_text)
    avg_prob = np.mean(probs)

    label = "🚨 Phishing" if avg_prob > 0.5 else "✅ Not Phishing"

    summary = f"""
    ### Prediction Result
    **Label:** {label}  
    **Phishing Probability:** {avg_prob:.4f}
    """

    # ---- LIME ----
    # lime_html, lime_list = get_lime_outputs(final_text)
    # lime_plot = plot_lime_bar_chart(lime_list)

    lime_html, lime_list = get_lime_outputs(final_text)
    lime_plot_path = plot_lime_bar_chart(lime_list)

    # ---- SHAP ----
    shap_plot = get_shap_outputs(final_text)

    #return summary, lime_html, lime_plot, shap_plot
    return summary, lime_html, lime_plot_path, shap_plot



# -------------------------------
# GRADIO UI
# -------------------------------
with gr.Blocks(theme=gr.themes.Soft(), css="""
    .main-title {
        text-align: center;
        font-size: 32px;
        font-weight: 700;
        margin-bottom: 5px;
    }
    .subtitle {
        text-align: center;
        color: gray;
        margin-bottom: 25px;
    }
    .result-box {
        padding: 15px;
        border-radius: 12px;
        background-color: #f8f9fa;
    }
""") as iface:

    # -------- Title Section --------
    gr.Markdown('<div class="main-title">🛡️ AI-Based Phishing Detection System</div>')
    gr.Markdown('<div style="font-size: 26px; text-align: center;">Multimodal Phishing Detection using SLMs and Explainability AI</div>')

    #gr.Markdown('<div class="subtitle">Multimodal Ensemble with LIME & SHAP Explainability</div>')

    # -------- Input Section --------
    # with gr.Group():
    #     input_text = gr.Textbox(
    #         lines=6,
    #         placeholder="Paste SMS, Email, or URL text here...",
    #         label="Input Text"
    #     )

    #     input_image = gr.Image(type="pil", label="Upload Screenshot (Optional)")

    #     analyze_btn = gr.Button("🚀 Analyze", size="lg", variant="primary")

# -------- Input Section --------
    with gr.Group():

        # Text and URL side-by-side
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

        # Image below them
        input_image = gr.Image(
            type="pil",
            label="🖼️ Upload Screenshot (Optional)"
        )

        analyze_btn = gr.Button("🚀 Analyze", size="lg", variant="primary")

    # -------- Results Section --------
    with gr.Group():
        output_summary = gr.Markdown()
        output_lime_html = gr.HTML()

        # ---- Side-by-side graphs ----
        with gr.Row(equal_height=True):
            # output_lime_plot = gr.Plot(label="🖍️ LIME Explanation")
            # output_shap_plot = gr.Image(label="🔍 SHAP Explanation")
            output_lime_plot = gr.Image(label="🖍️ LIME Explanation")
            output_shap_plot = gr.Image(label="🔍 SHAP Explanation")
    analyze_btn.click(
        analyze_input,
        inputs=[input_text, input_url, input_image],
        # inputs=[input_text, input_image],
        outputs=[
            output_summary,
            output_lime_html,
            output_lime_plot,
            output_shap_plot
        ]
    )


# Launch
iface.launch(share=True)




# -------------------------------
# RUN APP
# -------------------------------
# if __name__ == "__main__":
#     iface.launch(share=True)





# import gradio as gr
# import pytesseract
# from PIL import Image
# import numpy as np

# #from xai.lime_explainer import explain_text
# #from xai.shap_explainer import explain_text_shap
# from models.llm_ensemble import predict_all_models
# from xai.lime_wrapper import get_lime_explanation
# import pandas as pd
# import matplotlib.pyplot as plt
# # import os

# # def plot_lime_bar(lime_list, save_dir="outputs/lime_plots"):
# #     os.makedirs(save_dir, exist_ok=True)

# #     words = [w for w, _ in lime_list]
# #     weights = [v for _, v in lime_list]
# #     colors = ["red" if w > 0 else "green" for w in weights]

# #     plt.figure(figsize=(8, 4))
# #     plt.barh(words, weights, color=colors)
# #     plt.xlabel("Importance Weight")
# #     plt.title("LIME Feature Importance")
# #     plt.gca().invert_yaxis()

# #     save_path = os.path.join(save_dir, "lime_explanation.png")
# #     plt.tight_layout()
# #     plt.savefig(save_path)
# #     plt.close()

# #     return save_path

# import matplotlib.pyplot as plt


# def plot_lime_bar_chart(lime_list, top_k=10):
#     """
#     Creates a horizontal bar chart for LIME word importance
#     """
#     if not lime_list:
#         return None

#     # Take top-k absolute important words
#     lime_list = sorted(lime_list, key=lambda x: abs(x[1]), reverse=True)[:top_k]

#     words = [w for w, _ in lime_list]
#     weights = [v for _, v in lime_list]

#     colors = ["crimson" if w > 0 else "seagreen" for w in weights]

#     fig, ax = plt.subplots(figsize=(6, 4))
#     ax.barh(words, weights, color=colors)
#     ax.axvline(0, color="black", linewidth=0.8)

#     ax.set_title("LIME Explanation: Word Importance")
#     ax.set_xlabel("Contribution Weight")
#     ax.set_ylabel("Words")

#     plt.tight_layout()
#     plt.close(fig)
#     return fig


# # ---------- IMAGE → TEXT (OCR) ----------
# def extract_text_from_image(img):
#     if img is None:
#         return ""
#     return pytesseract.image_to_string(img)





# # ---------- ENSEMBLE LOGIC ----------
# def ensemble_predict(text_input, url_input, image_input):
#     final_text = ""

#     if image_input is not None:
#         final_text += extract_text_from_image(image_input) + " "

#     if text_input:
#         final_text += text_input + " "

#     if url_input:
#         final_text += url_input

#     if final_text.strip() == "":
#         return "❌ Please provide input", None, None, None

#     probs = predict_all_models(final_text)
#     avg_prob = np.mean(probs)

#     label = "🚨 PHISHING" if avg_prob > 0.5 else "✅ NOT PHISHING"

#     summary = f"""
# Prediction: {label}
# Ensemble phishing probability: {avg_prob:.4f}

# Model-wise probabilities:
# {probs}
# """

#     # -------- LIME --------
#     explanation = get_lime_explanation(final_text)
#     lime_html = explanation.as_html()
#     lime_list = explanation.as_list()

#     lime_plot_path = plot_lime_bar_chart(lime_list)

#     # -------- SHAP --------
#     #shap_plot_path = explain_text_shap(final_text)

#     #return summary, lime_html, lime_plot_path, shap_plot_path
#     return summary, lime_html, lime_plot_path, None


# iface = gr.Blocks(theme=gr.themes.Soft())

# with iface:
#     gr.Markdown(
#         """
#         # 🛡️ Multimodal Phishing Detection System  
#         **SLM Ensemble · OCR · LIME · SHAP**
#         """
#     )

#     with gr.Tab("🔎 Input"):
#         text_input = gr.Textbox(label="📩 Email / SMS Text", lines=5)
#         url_input = gr.Textbox(label="🌐 URL")
#         image_input = gr.Image(type="pil", label="🖼️ Screenshot (OCR)")
#         submit_btn = gr.Button("🚀 Analyze", variant="primary")

#     with gr.Tab("📊 Explainability"):
#         summary_output = gr.Textbox(
#             label="🔍 Prediction Summary",
#             lines=8,
#             interactive=False
#         )

#         lime_html_output = gr.HTML(label="🖍️ LIME Explanation (HTML)")

#         with gr.Row():
#             # lime_plot_output = gr.Image(label="🖍️ LIME Feature Importance")
#             lime_plot_output = gr.Plot(label="🖍️ LIME Feature Importance")
#             shap_plot_output = gr.Image(label="📈 SHAP Feature Importance")

#     submit_btn.click(
#         fn=ensemble_predict,
#         inputs=[text_input, url_input, image_input],
#         outputs=[
#             summary_output,
#             lime_html_output,
#             lime_plot_output,
#             shap_plot_output
#         ]
#     )



# # ---------- LAUNCH ----------
# if __name__ == "__main__":
#     iface.queue()
#     iface.launch(share=True)

