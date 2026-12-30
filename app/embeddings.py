import numpy as np

from app import models


def _normalise(tensor) -> np.ndarray:
    vector = tensor[0].detach().numpy().astype("float32")
    return vector / np.linalg.norm(vector)


def image_vectors(image):
    """Return (clip_vector, dino_vector) for one RGB image."""
    import torch
    clip_model, clip_processor = models.clip()
    dino_model, dino_processor = models.dino()
    with torch.no_grad():
        pixels = clip_processor(images=image, return_tensors="pt")["pixel_values"]
        pooled = clip_model.vision_model(pixel_values=pixels).pooler_output
        clip_vector = clip_model.visual_projection(pooled)
        inputs = dino_processor(images=image, return_tensors="pt")
        dino_vector = dino_model(**inputs).last_hidden_state[:, 0]
    return _normalise(clip_vector), _normalise(dino_vector)


def text_vector(text: str) -> np.ndarray:
    import torch
    model, processor = models.clip()
    with torch.no_grad():
        inputs = processor(text=[text], return_tensors="pt", padding=True)
        pooled = model.text_model(**inputs).pooler_output
        return _normalise(model.text_projection(pooled))
