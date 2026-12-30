"""Reads catalogue/<category>/<image> plus an optional products.json."""
import json
import re
from pathlib import Path

from app import config


def clean(text: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", text.strip().lower()).strip("-")


def read(folder: Path) -> list[dict]:
    listed = {}
    index = folder / "products.json"
    if index.exists():
        entries = json.loads(index.read_text(encoding="utf-8"))
        entries = entries if isinstance(entries, list) else [entries]
        listed = {e["image_path"]: e for e in entries}

    products = []
    for path in sorted(folder.glob("*/*")):
        if path.suffix.lower() not in config.EXTENSIONS:
            continue
        relative = path.relative_to(folder).as_posix()
        entry = listed.get(relative, {})
        category = clean(entry.get("category") or path.parent.name)
        products.append({
            "product_id": str(entry.get("product_id") or f"{category}_{clean(path.stem)}"),
            "barcode": entry.get("barcode"),
            "category": category,
            "image_path": relative,
            "metadata": entry.get("metadata", {}),
            "source": path,
        })
    return products
