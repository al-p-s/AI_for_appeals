from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Union

from src.appeal_processor.config import CLASSIFIER_BACKEND
from src.appeal_processor.pipeline.classifier import classify_hierarchy, format_preds
from src.appeal_processor.pipeline.field_classifier import classify_all_fields
from src.appeal_processor.pipeline.ner import extract_entities
from src.appeal_processor.pipeline.ocr_glm import extract_text_from_pdf
from src.appeal_processor.pipeline.summarizer import summarize

logger = logging.getLogger(__name__)


@dataclass
class AppealResult:
    summary: str
    l2: list[tuple[dict, float]]
    l3: list[tuple[dict, float]]
    l4: list[tuple[dict, float]]
    fields: dict[str, str]
    entities: dict[str, list[str]]

    @property
    def l2_text(self) -> str:
        return format_preds(self.l2)

    @property
    def l3_text(self) -> str:
        return format_preds(self.l3)

    @property
    def l4_text(self) -> str:
        return format_preds(self.l4)

    @property
    def l4_codes(self) -> list[str]:
        return [c["code"] for c, _ in self.l4]


def extract_text(file_path: Union[Path, str], dpi: int = 150) -> str:
    path_str = str(file_path)
    logger.info(f"OCR started: {path_str}")

    text = extract_text_from_pdf(path_str, dpi=dpi)

    if not text.strip():
        logger.warning(f"GLM-OCR failed on {path_str}. Falling back to PaddleOCR.")
        # Lazy import avoids loading PaddleOCR/EasyOCR unless fallback is triggered
        from src.appeal_processor.pipeline.ocr_paddle import pdf_extract as paddle_pdf_extract
        text = paddle_pdf_extract(path_str)

    logger.info(f"OCR finished: {path_str} | {len(text)} symbols")
    logger.info("=" * 20 + " RAW OCR TEXT " + "=" * 20)
    logger.info(f"\n{text}\n")
    logger.info("=" * 54)
    return text


def process_text(text: str) -> AppealResult:
    summary = summarize(text)

    hierarchy_input = text if CLASSIFIER_BACKEND == "tdecision" else summary
    pred_l2, pred_l3, pred_l4 = classify_hierarchy(hierarchy_input)

    logger.info(f"Summary: {summary}")
    logger.info(f"L2 predictions: {[(c['code'], c['name'], round(s, 3)) for c, s in pred_l2]}")
    logger.info(f"L3 predictions: {[(c['code'], c['name'], round(s, 3)) for c, s in pred_l3]}")
    logger.info(f"L4 predictions: {[(c['code'], c['name'], round(s, 3)) for c, s in pred_l4]}")

    field_predictions = classify_all_fields(text)
    entities = extract_entities(text)

    if any(entities.get(k) for k in ["SENDER_ORG", "EXTERNAL_NUMBER", "EXTERNAL_DATE"]):
        logger.info(
            f"Sender Info Extracted: Org='{entities.get('SENDER_ORG')}', "
            f"Num='{entities.get('EXTERNAL_NUMBER')}', Date='{entities.get('EXTERNAL_DATE')}'"
        )

    return AppealResult(
        summary=summary,
        l2=pred_l2,
        l3=pred_l3,
        l4=pred_l4,
        fields=field_predictions,
        entities=entities,
    )


def process_file(file_path: Union[Path, str], dpi: int = 150) -> AppealResult:
    text = extract_text(file_path, dpi=dpi)
    return process_text(text)
