"""Models download automatically on first use and are cached by Hugging Face."""
from functools import lru_cache

from app import config


@lru_cache
def clip():
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(config.CLIP_MODEL).eval()
    return model, CLIPProcessor.from_pretrained(config.CLIP_MODEL)


@lru_cache
def dino():
    from transformers import AutoImageProcessor, AutoModel
    model = AutoModel.from_pretrained(config.DINO_MODEL).eval()
    return model, AutoImageProcessor.from_pretrained(config.DINO_MODEL)
