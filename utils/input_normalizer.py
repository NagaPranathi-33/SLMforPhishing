from utils.ocr_utils import extract_text_from_image


def normalize_input(text=None, url=None, image=None):
    unified_text = ""

    if text:
        unified_text += "[TEXT]\n" + text.strip() + "\n\n"

    if url:
        unified_text += "[URL]\n" + url.strip() + "\n\n"

    if image is not None:
        ocr_text = extract_text_from_image(image)
        unified_text += "[IMAGE_OCR]\n" + ocr_text.strip() + "\n\n"

    return unified_text.strip()
