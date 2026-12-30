from pydantic import BaseModel


class Product(BaseModel):
    product_id: str
    barcode: str | None = None
    category: str
    image_path: str
    metadata: dict = {}
    score: float


class SearchResult(BaseModel):
    detected_category: str
    same_category: list[Product]
    similar_design: list[Product]


class ProcessResult(BaseModel):
    processed: int
    failed: list[str]
    total_products: int
