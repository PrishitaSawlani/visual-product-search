# Visual Product Search

Find similar products from a photo, using FastAPI, CLIP and DINOv2.
Results come in two groups: the same category, then similar designs from other categories.

## Demo

![Home page](screenshots/home.png)
![Search results](screenshots/results.png)
![Search results](screenshots/result6.png)
![Search results](screenshots/result7.png)

## Run

Use Python 3.10 to 3.12.

    python -m venv .venv
    .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn app.main:app

Open http://127.0.0.1:8000 for the web page, or /docs for the API.

The first processing run needs internet to download the models.

## Use

1. Put images in `catalogue/<category>/`. Optionally copy `products.sample.json`
   to `products.json` and add your product details.
2. `POST /images/process` with nothing filled in (untick "Send empty value").
3. `POST /images/search` with a query photo.

## How it works

- Same category: weighted CLIP and DINOv2 cosine similarity.
- Other categories: DINOv2 similarity above `DESIGN_CUTOFF` (see `app/config.py`).
- Vectors are stored in `data/vectors.npz`, details in `data/metadata.json`.
