import logging
from typing import Dict
import torch

from src.appeal_processor.config import CLASSIFIER_BACKEND
from src.appeal_processor.loaders import keryx_loader as kx
from src.appeal_processor.loaders.tdecision_loader import get_tdecision

logger = logging.getLogger(__name__)

CONSIDERATION_TYPE_MAPPING = {
    "первичное": "0",
    "повторное": "1",
    "неоднократное": "2",
}

FIELD_INSTRUCTIONS: Dict[str, str] = {
    "AppealKind": "Определи вид обращения гражданина (заявление, жалоба, предложение или не обращение).",
    "ConsiderationType": "Определи тип рассмотрения обращения: первичное, повторное или неоднократное.",
    "ItemID": "Определи форму поступления обращения (в электронной форме, в письменной форме, устно и т.д.).",
    "DeliveryTypeId": "Определи источник поступления обращения (через какую организацию, портал или ведомство оно поступило).",
    "RegistrationPlaceId": "Определи муниципальное образование или район г. Челябинска, к которому относится место события в обращении.",
    "StatusId": "Определи правовой статус / тип сути обращения по справочнику.",
    "PetitionerCategory": "Определи социальную/льготную категорию заявителя; если в тексте не указана, выбери 'категория не установлена'.",
    "PetitionerDistrict": "Определи район проживания заявителя в г. Челябинске (или 'Иногородние').",
}


def classify_field(text, candidates, keryx_model, batch_size=64):
    tokenizer, model = keryx_model
    scores = []
    for i in range(0, len(candidates), batch_size):
        batch = candidates[i:i + batch_size]
        enc = tokenizer(
            [text] * len(batch), batch,
            return_tensors="pt", truncation=True, max_length=512, padding=True
        ).to("cuda")
        # ponytail: inference_mode is a C++ level speed upgrade over no_grad
        with torch.inference_mode():
            logits = model(**enc).logits
        scores.extend(logits[:, 0].tolist())
    return candidates[scores.index(max(scores))]


def classify_all_fields_keryx(text: str) -> dict:
    predictions = {}
    for field_name, (keryx_model, candidates) in kx.field_models.items():
        predictions[field_name] = classify_field(text, candidates, keryx_model)
    return predictions


def classify_all_fields_tdecision(text: str) -> dict:
    """Classify the 8 reference fields using fine-tuned T-Decision-1."""
    engine = get_tdecision()
    predictions = {}
    for cfg in engine.fields_config:
        field_name = cfg["field_name"]
        candidates = cfg["field_candidates"]
        instr = FIELD_INSTRUCTIONS.get(field_name, f"Определи значение поля {field_name}.")
        scored = engine.score_options(text, instr, candidates, adapter_name="fields")
        predictions[field_name] = max(scored, key=lambda x: x[1])[0]
    return predictions


def classify_all_fields(text: str) -> dict:
    if CLASSIFIER_BACKEND == "tdecision":
        predictions = classify_all_fields_tdecision(text)
    elif CLASSIFIER_BACKEND == "keryx":
        predictions = classify_all_fields_keryx(text)
    else:
        raise ValueError(f"Unsupported CLASSIFIER_BACKEND={CLASSIFIER_BACKEND!r}; expected 'tdecision' or 'keryx'")

    if "ConsiderationType" in predictions:
        value = predictions["ConsiderationType"]
        value_lower = value.lower().strip()
        if value_lower in CONSIDERATION_TYPE_MAPPING:
            predictions["ConsiderationType"] = CONSIDERATION_TYPE_MAPPING[value_lower]

    logger.info(f"Field predictions: {predictions}")
    return predictions
