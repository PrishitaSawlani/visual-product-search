from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import config
from app.routes import router

config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Visual Product Search")
app.include_router(router)
app.mount("/data/images", StaticFiles(directory=config.IMAGES_DIR), name="images")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(config.ROOT / "app" / "index.html")
