from app import embeddings


def detect(clip_vector, categories: list[str]) -> str:
    """Zero-shot: pick the category name CLIP finds closest to the image."""
    return max(categories, key=lambda name: float(
        clip_vector @ embeddings.text_vector(f"a product photo of {name}")))
