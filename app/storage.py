import json

import numpy as np

from app import config


def load():
    """Return (metadata, vectors), both keyed by product_id."""
    meta_file = config.DATA_DIR / "metadata.json"
    if not meta_file.exists():
        return {}, {}
    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    with np.load(config.DATA_DIR / "vectors.npz") as saved:
        vectors = {str(i): (c, d) for i, c, d in zip(saved["ids"], saved["clip"], saved["dino"])}
    return metadata, vectors


def save(metadata: dict, vectors: dict):
    config.DATA_DIR.mkdir(exist_ok=True)
    ids = list(vectors)
    np.savez(config.DATA_DIR / "vectors.npz", ids=np.array(ids),
             clip=np.stack([vectors[i][0] for i in ids]),
             dino=np.stack([vectors[i][1] for i in ids]))
    (config.DATA_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
