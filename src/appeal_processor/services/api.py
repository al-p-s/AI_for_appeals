from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.appeal_processor.config import API_LOG_PATH
from src.appeal_processor.loaders.keryx_loader import load_keryx_models
from src.appeal_processor.logging_config import setup_logging
from src.appeal_processor.pipeline.core import process_text


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(API_LOG_PATH)
    logger = logging.getLogger("API")
    logger.info("=" * 60)
    logger.info("Preloading KERYX models for fast inference...")
    load_keryx_models()
    logger.info("Server has started successfully!")
    logger.info("Swagger UI: http://127.0.0.1:8000/docs")
    logger.info("=" * 60)
    yield


app = FastAPI(title="Appeal Processing API", lifespan=lifespan)


class AppealRequest(BaseModel):
    text: str


@app.post("/api/v1/process")
def process_appeal(request: AppealRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Empty text provided")

    try:
        result = process_text(request.text)

        return {
            "summary": result.summary,
            "classification": {
                "L2": result.l2_text,
                "L3": result.l3_text,
                "L4": result.l4_text,
            },
            "fields": result.fields,
            "entities": result.entities,
        }
    except Exception:
        logging.exception("Pipeline failed")
        raise HTTPException(status_code=500, detail="Internal server error")
