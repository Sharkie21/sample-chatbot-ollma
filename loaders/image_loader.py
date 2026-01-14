# import ollama

# def load_image(path: str) -> str:
#     response = ollama.chat(
#         model="llava:7b",
#         messages=[{
#             "role": "user",
#             "content": "Extract and describe all text in this image.",
#             "images": [path]
#         }]
#     )
#     return response["message"]["content"]


import os
import ollama

def load_images_from_folder(folder_path):
    supported_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff")
    images = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith(supported_extensions)
    ]
    return images

def generate_image_description(image_path):
    """
    Uses LLaVA to generate a text description for an image.
    This allows the image to be 'read' by the embedding model.
    """
    try:
        response = ollama.chat(
            model="llava:7b",
            messages=[
                {
                    "role": "user",
                    "content": "Describe this image in detail.",
                    "images": [image_path]
                }
            ]
        )
        return response["message"]["content"]
    except Exception as e:
        print(f"Error describing {image_path}: {e}")
        return "Error reading image."
