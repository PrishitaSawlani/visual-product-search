from app import category, config


def run(query, metadata, vectors, top_k, chosen=None):
    query_clip, query_dino = query
    categories = sorted({p["category"] for p in metadata.values()})
    detected = chosen or category.detect(query_clip, categories)

    same, design = [], []
    for product_id, product in metadata.items():
        clip_vector, dino_vector = vectors[product_id]
        dino_score = float(query_dino @ dino_vector)
        if product["category"] == detected:
            score = (config.CLIP_WEIGHT * float(query_clip @ clip_vector)
                     + (1 - config.CLIP_WEIGHT) * dino_score)
            same.append({**product, "score": round(score, 4)})
        elif dino_score >= config.DESIGN_CUTOFF:
            design.append({**product, "score": round(dino_score, 4)})

    def best(items):
        return sorted(items, key=lambda p: p["score"], reverse=True)[:top_k]

    return {"detected_category": detected,
            "same_category": best(same), "similar_design": best(design)}
