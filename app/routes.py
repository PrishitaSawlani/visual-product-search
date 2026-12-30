import re
import threading

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps

from app import catalogue, config, embeddings, schemas, search, storage

router = APIRouter(prefix="/images")
lock = threading.Lock()


def open_image(source):
    return ImageOps.exif_transpose(Image.open(source)).convert("RGB")


@router.post("/process", response_model=schemas.ProcessResult)
def process(files: list[UploadFile] = File(default=[]), category: str = Form(default="")):
    """Upload images with a category, or send nothing to process the catalogue folder."""
    category = catalogue.clean(category)
    if files:
        if not category:
            raise HTTPException(400, "category is required for uploads")
        items = []
        for upload in files:
            name = catalogue.clean((upload.filename or "image").rsplit(".", 1)[0])
            product_id = f"{category}_{name}"
            items.append({"product_id": product_id, "barcode": None, "category": category,
                          "image_path": upload.filename or name, "metadata": {},
                          "source": upload.file})
    else:
        items = catalogue.read(config.CATALOGUE_DIR)

    with lock:
        metadata, vectors = storage.load()
        config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        done, failed = 0, []
        for item in items:
            source = item.pop("source")
            try:
                image = open_image(source)
                vectors[item["product_id"]] = embeddings.image_vectors(image)
            except (OSError, ValueError) as error:
                failed.append(f"{item['image_path']}: {error}")
                continue
            saved = f"{catalogue.clean(item['product_id'])}.jpg"
            image.save(config.IMAGES_DIR / saved)
            item["image_path"] = f"data/images/{saved}"
            metadata[item["product_id"]] = item
            done += 1
        if done:
            storage.save(metadata, vectors)
    return {"processed": done, "failed": failed, "total_products": len(metadata)}


@router.post("/search", response_model=schemas.SearchResult)
def search_image(file: UploadFile = File(...), top_k: int = Form(default=5, ge=1, le=50),
                 category: str = Form(default="")):
    with lock:
        metadata, vectors = storage.load()
    if not metadata:
        raise HTTPException(400, "No products yet. Call /images/process first.")
    chosen = catalogue.clean(category) or None
    if chosen and chosen not in {p["category"] for p in metadata.values()}:
        raise HTTPException(400, f"Unknown category: {chosen}")
    try:
        image = open_image(file.file)
    except (OSError, ValueError):
        raise HTTPException(400, "Could not read that image")
    return search.run(embeddings.image_vectors(image), metadata, vectors, top_k, chosen)


@router.get("/catalogue")
def keyword_search(q: str = ""):
    """All products, or those where every keyword starts a word in the details."""
    with lock:
        metadata, _ = storage.load()
    terms = re.findall(r"[a-z0-9]+", q.lower())

    def matches(p):
        text = " ".join(map(str, [p["product_id"], p.get("barcode") or "", p["category"],
                                  *p.get("metadata", {}).values()])).lower()
        words = re.findall(r"[a-z0-9]+", text)
        return all(any(w.startswith(t) for w in words) for t in terms)

    return {"total": len(metadata), "items": [p for p in metadata.values() if matches(p)]}
