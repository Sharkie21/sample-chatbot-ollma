# import fitz

# def load_pdf(path: str) -> str:
#     doc = fitz.open(path)
#     return "\n".join(page.get_text() for page in doc)


import os
import fitz  # PyMuPDF

def load_pdf(path, image_output_dir="./data/images"):
    doc = fitz.open(path)
    text_docs = []
    images = []

    for i, page in enumerate(doc):
        # Extract text
        text = page.get_text("text")
        if text.strip():
            text_docs.append({"page_content": text})

        # Extract images
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)
            img_path = os.path.join(image_output_dir, f"{os.path.basename(path)}_{i}_{img_index}.png")
            pix.save(img_path)
            pix = None
            images.append(img_path)

    return text_docs, images
