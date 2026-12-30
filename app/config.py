from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOGUE_DIR = ROOT / "catalogue"
DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"

CLIP_MODEL = "openai/clip-vit-base-patch32"
DINO_MODEL = "facebook/dinov2-small"

CLIP_WEIGHT = 0.5      # same category: CLIP share of the score (rest is DINOv2)
DESIGN_CUTOFF = 0.6    # other categories: minimum DINOv2 similarity (tune this)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
