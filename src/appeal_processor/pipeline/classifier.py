# classification funcs
# 1. classify_hierarchy(summary) - cascade multilabel-classification
# by levels L2 -> L3 -> L4

import logging
from typing import List, Optional, Tuple
import torch

from src.appeal_processor.config import (
    CLASSIFIER_BACKEND,
    TDECISION_REL_THRESHOLD_L2,
    TDECISION_REL_THRESHOLD_L3,
    TDECISION_REL_THRESHOLD_L4,
)
from src.appeal_processor.loaders import keryx_loader as kx
from src.appeal_processor.loaders.tdecision_loader import get_tdecision, to_l2

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def format_preds(preds):
    return "\n".join(f"{c['code']} {c['name']}" for c, s in preds)


def get_children(cats, parent_code, level):
    prefix = ".".join(parent_code.split(".")[:level])
    return [c for c in cats if c["code"].startswith(prefix + ".")]


def classify_level_multi(summary, candidates, tokenizer_model, threshold, prefix="", batch_size=64):
    tokenizer, model = tokenizer_model
    names = [prefix + c["name"] for c in candidates]

    scores = []
    for i in range(0, len(names), batch_size):
        batch_names = names[i:i + batch_size]
        enc = tokenizer(
            [summary] * len(batch_names), batch_names,
            return_tensors="pt", truncation=True, max_length=512, padding=True
        ).to("cuda")
        with torch.no_grad():
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
        scores.extend(probs[:, 0].tolist())

    scored = list(zip(candidates, scores))
    max_score = max(scores)
    result = [(c, s) for c, s in scored if s >= max_score * threshold]

    if not result:
        result = [max(scored, key=lambda x: x[1])]
    return result


def classify_hierarchy_keryx(summary: str):
    pred_l2 = classify_level_multi(summary, kx.cats_l2, kx.keryx_l2, kx.THRESHOLD_L2)

    pred_l3 = []
    for l2, l2_score in pred_l2:
        cands_l3 = get_children(kx.cats_l3, l2["code"], 2)
        l2_name = kx.name_by_code.get(l2["code"], "")
        if cands_l3:
            for l3, l3_score in classify_level_multi(
                summary, cands_l3, kx.keryx_l3, kx.THRESHOLD_L3, prefix=f"{l2_name} → "
            ):
                pred_l3.append((l3, l3_score))

    pred_l4 = []
    for l3, l3_score in pred_l3:
        cands_l4 = get_children(kx.cats_l4, l3["code"], 3)
        l3_name = kx.name_by_code.get(l3["code"], "")
        l2_code = ".".join(l3["code"].split(".")[:2]) + ".0000.0000"
        l2_name = kx.name_by_code.get(l2_code, "")
        if cands_l4:
            for l4, l4_score in classify_level_multi(
                summary, cands_l4, kx.keryx_l4, kx.THRESHOLD_L4,
                prefix=f"{l2_name} → {l3_name} → "
            ):
                pred_l4.append((l4, l4_score))

    return pred_l2, pred_l3, pred_l4


def _select_tdecision_by_rel_threshold(
    scored_items: List[Tuple[dict, float]],
    rel_thresh: float,
    max_items: Optional[int] = None,
) -> List[Tuple[dict, float]]:
    if not scored_items:
        return []
    ordered = sorted(scored_items, key=lambda x: -x[1])
    if rel_thresh <= 0.0 or rel_thresh >= 1.0:
        return [ordered[0]]
    max_s = ordered[0][1]
    res = [(c, s) for c, s in ordered if s >= max_s * rel_thresh]
    if max_items is not None:
        res = res[:max_items]
    return res or [ordered[0]]


def classify_hierarchy_tdecision(text: str):
    """Cascade L2 -> L3 -> L4 classification using fine-tuned T-Decision-1 on raw appeal text."""
    engine = get_tdecision()

    l2_probs = engine.score_options(
        text,
        "Определи основной тематический раздел классификатора обращений граждан (уровень L2).",
        [c["name"] for c in engine.cats_l2],
        adapter_name="hierarchy",
    )
    scored_l2 = [(c, p) for c, (_, p) in zip(engine.cats_l2, l2_probs)]
    pred_l2 = _select_tdecision_by_rel_threshold(scored_l2, TDECISION_REL_THRESHOLD_L2, max_items=4)

    pred_l3: List[Tuple[dict, float]] = []
    seen_l3 = set()
    for l2_cat, _ in pred_l2:
        cands_l3 = engine.l3_by_l2.get(l2_cat["code"], [])
        if not cands_l3:
            continue
        l3_probs = engine.score_options(
            text,
            f"Выбери подтему (L3) в разделе «{l2_cat['name']}».",
            [c["name"] for c in cands_l3],
            adapter_name="hierarchy",
        )
        scored_l3 = [(c, p) for c, (_, p) in zip(cands_l3, l3_probs)]
        for l3_cat, l3_score in _select_tdecision_by_rel_threshold(
            scored_l3, TDECISION_REL_THRESHOLD_L3, max_items=4
        ):
            if l3_cat["code"] not in seen_l3:
                seen_l3.add(l3_cat["code"])
                pred_l3.append((l3_cat, l3_score))

    pred_l4: List[Tuple[dict, float]] = []
    seen_l4 = set()
    for l3_cat, _ in pred_l3:
        cands_l4 = engine.l4_by_l3.get(l3_cat["code"], [])
        if not cands_l4:
            continue
        l2_name = engine.name_by_l2.get(to_l2(l3_cat["code"]), "")
        l4_probs = engine.score_options(
            text,
            f"Выбери конкретный вопрос (L4) в ветке «{l2_name} -> {l3_cat['name']}».",
            [c["name"] for c in cands_l4],
            adapter_name="hierarchy",
        )
        scored_l4 = [(c, p) for c, (_, p) in zip(cands_l4, l4_probs)]
        for l4_cat, l4_score in _select_tdecision_by_rel_threshold(scored_l4, TDECISION_REL_THRESHOLD_L4):
            if l4_cat["code"] not in seen_l4:
                seen_l4.add(l4_cat["code"])
                pred_l4.append((l4_cat, l4_score))

    return pred_l2, pred_l3, pred_l4


def classify_hierarchy(text: str):
    if CLASSIFIER_BACKEND == "tdecision":
        return classify_hierarchy_tdecision(text)
    if CLASSIFIER_BACKEND == "keryx":
        return classify_hierarchy_keryx(text)
    raise ValueError(f"Unsupported CLASSIFIER_BACKEND={CLASSIFIER_BACKEND!r}; expected 'tdecision' or 'keryx'")
