"""QLoRA fine-tuning of T-Decision-1-4B on dataset_2930_aug.json (L2-L4) + balanced target_fields_v3.json."""

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.appeal_processor.config import (  # noqa: E402
    CATS_L2_PATH,
    CATS_L3_PATH,
    CATS_L4_PATH,
    FIELDS_CONFIG_PATH,
    TARGET_FIELDS_PATH,
    TDECISION_MODEL_DIR,
    TEST_DATASET_PATH as TEST_CATS_PATH,
)
from src.appeal_processor.loaders.tdecision_loader import LABELS, to_l2, to_l3  # noqa: E402
from src.appeal_processor.pipeline.field_classifier import FIELD_INSTRUCTIONS  # noqa: E402

MODEL_ID = str(TDECISION_MODEL_DIR) if TDECISION_MODEL_DIR.is_dir() else "t-tech/T-Decision-1-4B"

AUG_DATASET_PATH = PROJECT_ROOT / "data" / "sets_to_learn" / "dataset_2930_aug.json"
RAW_APPEALS_1340_PATH = PROJECT_ROOT / "data" / "sets_to_learn" / "appeals_w_cats" / "appeals_w_cats_1340.json"
FIELDS_TRAIN_PATH = PROJECT_ROOT / "data" / "sets_to_learn" / "fields" / "target_fields_v3.json"
ADAPTER_OUT_DIR = PROJECT_ROOT / "models" / "T-Decision-1-4B-qlora"

MAX_TRAIN_TOKENS = 1536

FIELD_CAP_BY_NAME = {
    "ConsiderationType": 50,
    "AppealKind": 120,
    "StatusId": 120,
    "ItemID": 120,
    "DeliveryTypeId": 140,
    "RegistrationPlaceId": 140,
    "PetitionerCategory": 140,
    "PetitionerDistrict": 140,
}

SPECIALIZED_FIELD_CAP_BY_NAME = {
    "ConsiderationType": 80,
    "AppealKind": 300,
    "StatusId": 300,
    "ItemID": 350,
    "DeliveryTypeId": 300,
    "RegistrationPlaceId": 260,
    "PetitionerCategory": 300,
    "PetitionerDistrict": 200,
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _extract_cand_pairs(cands: List) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for c in cands:
        if isinstance(c, dict):
            code = str(c.get("code", "")).strip()
            name = str(c.get("name", "")).strip()
            if code and name:
                pairs.append((code, name))
        elif isinstance(c, str) and " " in c:
            code, name = c.split(" ", 1)
            pairs.append((code.strip(), name.strip()))
    return pairs


def _truncate_state_chars(text: str) -> str:
    text = text.strip()
    if len(text) > 12000:
        return text[:9000] + "\n...\n" + text[-3000:]
    return text


def build_hierarchy_examples(
    records: List[dict],
    cats_l2: List[dict],
    cats_l3: List[dict],
    cats_l4: List[dict],
    name_by_l2: Dict[str, str],
    raw_text_by_file: Optional[Dict[str, str]] = None,
) -> Tuple[List[dict], int, int]:
    l3_by_l2: Dict[str, List[dict]] = defaultdict(list)
    for c in cats_l3:
        l3_by_l2[to_l2(c["code"])].append(c)
    l4_by_l3: Dict[str, List[dict]] = defaultdict(list)
    for c in cats_l4:
        l4_by_l3[to_l3(c["code"])].append(c)

    l2_names = [c["name"] for c in cats_l2]
    l2_code_to_name = {c["code"]: c["name"] for c in cats_l2}
    l3_code_to_name = {c["code"]: c["name"] for c in cats_l3}

    examples: List[dict] = []
    raw_used = 0
    summary_used = 0
    for r in records:
        fname = r.get("file_name", "")
        raw_text = raw_text_by_file.get(fname, "").strip() if raw_text_by_file else ""
        if raw_text:
            state_text = _truncate_state_chars(raw_text)
            raw_used += 1
        else:
            state_text = r["summary"]
            summary_used += 1

        # L2 example
        true_l2_codes = [s.split(" ")[0].strip() for s in r.get("true_l2", [])]
        pos_l2 = [l2_code_to_name[c] for c in true_l2_codes if c in l2_code_to_name]
        if pos_l2:
            examples.append(
                {
                    "task": "L2",
                    "state": state_text,
                    "instructions": "Определи основной тематический раздел классификатора обращений граждан (уровень L2).",
                    "options": list(l2_names),
                    "positives": list(dict.fromkeys(pos_l2)),
                }
            )

        # L3 examples (one per true_l2 branch with >=2 candidates)
        true_l3_codes = {s.split(" ")[0].strip() for s in r.get("true_l3", [])}
        for l2_code in true_l2_codes:
            cands = r.get("candidates_l3", {}).get(l2_code, []) or l3_by_l2.get(l2_code, [])
            cand_pairs = _extract_cand_pairs(cands)
            if len(cand_pairs) < 2:
                continue
            pos_l3 = [name for code, name in cand_pairs if code in true_l3_codes]
            if not pos_l3:
                continue
            l2_name = name_by_l2.get(l2_code, l2_code)
            examples.append(
                {
                    "task": "L3",
                    "state": state_text,
                    "instructions": f"Выбери подтему (L3) в разделе «{l2_name}».",
                    "options": [name for _, name in cand_pairs],
                    "positives": list(dict.fromkeys(pos_l3)),
                }
            )

        # L4 examples (one per true_l3 branch with >=2 candidates)
        true_l4_codes = {s.split(" ")[0].strip() for s in r.get("true_l4", [])}
        for l3_code in true_l3_codes:
            cands = r.get("candidates_l4", {}).get(l3_code, []) or l4_by_l3.get(l3_code, [])
            cand_pairs = _extract_cand_pairs(cands)
            if len(cand_pairs) < 2:
                continue
            pos_l4 = [name for code, name in cand_pairs if code in true_l4_codes]
            if not pos_l4:
                continue
            l2_name = name_by_l2.get(to_l2(l3_code), "")
            l3_name = l3_code_to_name.get(l3_code, l3_code)
            examples.append(
                {
                    "task": "L4",
                    "state": state_text,
                    "instructions": f"Выбери конкретный вопрос (L4) в ветке «{l2_name} -> {l3_name}».",
                    "options": [name for _, name in cand_pairs],
                    "positives": list(dict.fromkeys(pos_l4)),
                }
            )

    return examples, raw_used, summary_used


def build_balanced_field_examples(
    records: List[dict],
    fields_cfg: List[dict],
    is_train: bool,
    rng: random.Random,
    cap_by_name: Optional[Dict[str, int]] = None,
    rare_floor: int = 25,
) -> List[dict]:
    active_caps = cap_by_name if cap_by_name is not None else FIELD_CAP_BY_NAME
    examples: List[dict] = []
    for cfg in fields_cfg:
        fname = cfg["field_name"]
        candidates = cfg["field_candidates"]
        cand_set = set(candidates)
        instr = FIELD_INSTRUCTIONS.get(fname, f"Определи значение поля {fname}.")

        by_class: Dict[str, List[dict]] = defaultdict(list)
        for r in records:
            val = str(r.get(fname, "")).strip()
            text = str(r.get("text", "")).strip()
            if not val or not text or val not in cand_set:
                continue
            ex = {
                "task": f"field:{fname}",
                "state": _truncate_state_chars(text),
                "instructions": instr,
                "options": list(candidates),
                "positives": [val],
            }
            by_class[val].append(ex)

        if not is_train:
            for cls_list in by_class.values():
                examples.extend(cls_list)
            continue

        cap = active_caps.get(fname, 140)
        for _, cls_list in by_class.items():
            n = len(cls_list)
            if n < rare_floor:
                target_n = min(n * 2, rare_floor)
                sampled = list(cls_list)
                while len(sampled) < target_n:
                    sampled.append(rng.choice(cls_list))
                examples.extend(sampled)
            elif n > cap:
                examples.extend(rng.sample(cls_list, cap))
            else:
                examples.extend(cls_list)

    return examples


def encode_decision_item(
    ex: dict,
    tokenizer,
    token_ids: List[int],
    shuffle_options: bool,
    rng: random.Random,
    max_train_tokens: int = MAX_TRAIN_TOKENS,
) -> Optional[Tuple[List[int], List[int], torch.Tensor]]:
    options = list(ex["options"])
    if shuffle_options:
        rng.shuffle(options)

    pos_set = set(ex["positives"])
    pos_indices = [i for i, opt in enumerate(options) if opt in pos_set]
    if not pos_indices:
        return None

    codes = LABELS[: len(options)]
    options_block = "\n".join(f"{code}: {opt}" for code, opt in zip(codes, options))

    def _build_prompt(state_s: str) -> str:
        state_json = json.dumps(state_s, ensure_ascii=False, separators=(",", ":"))
        content = (
            "Decide using the state below. Return only the label of the best option.\n"
            f"State:\n{state_json}\n"
            f"Question:\n{ex['instructions']}\n"
            f"Options:\n{options_block}"
        )
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    state_str = _truncate_state_chars(str(ex["state"]))
    empty_ids = tokenizer.encode(_build_prompt(""), add_special_tokens=False)
    state_budget = max(192, max_train_tokens - len(empty_ids) - 16)
    state_ids = tokenizer.encode(state_str, add_special_tokens=False)

    def _fit_state(budget: int) -> str:
        if len(state_ids) <= budget:
            return state_str
        head_n = int(budget * 0.75)
        tail_n = budget - head_n - 4
        if tail_n > 20:
            head_txt = tokenizer.decode(state_ids[:head_n], skip_special_tokens=True)
            tail_txt = tokenizer.decode(state_ids[-tail_n:], skip_special_tokens=True)
            return head_txt + "\n...\n" + tail_txt
        return tokenizer.decode(state_ids[:budget], skip_special_tokens=True)

    fitted_state = _fit_state(state_budget)
    ids = tokenizer.encode(_build_prompt(fitted_state), add_special_tokens=False)
    if len(ids) > max_train_tokens:
        shrunk_budget = max(128, state_budget - (len(ids) - max_train_tokens + 16))
        fitted_state = _fit_state(shrunk_budget)
        ids = tokenizer.encode(_build_prompt(fitted_state), add_special_tokens=False)

    assert ids[-3:] == empty_ids[-3:], "Assistant generation suffix was truncated!"

    opt_token_ids = token_ids[: len(options)]
    target = torch.zeros(len(options), dtype=torch.float32)
    weight = 1.0 / len(pos_indices)
    for idx in pos_indices:
        target[idx] = weight
    return ids, opt_token_ids, target


def collate_left_padded(
    encoded_items: List[Tuple[List[int], List[int], torch.Tensor]],
    pad_token_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]], List[torch.Tensor]]:
    max_len = max(len(ids) for ids, _, _ in encoded_items)
    bsz = len(encoded_items)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    opt_ids_list: List[List[int]] = []
    targets_list: List[torch.Tensor] = []

    for i, (ids, opt_ids, target) in enumerate(encoded_items):
        seq_len = len(ids)
        input_ids[i, max_len - seq_len :] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, max_len - seq_len :] = 1
        opt_ids_list.append(opt_ids)
        targets_list.append(target)

    return input_ids, attn_mask, opt_ids_list, targets_list


def make_length_bucketed_batches(
    examples: List[dict],
    batch_size: int,
    rng: random.Random,
) -> List[List[dict]]:
    if batch_size <= 1:
        shuffled = list(examples)
        rng.shuffle(shuffled)
        return [[ex] for ex in shuffled]

    # Approximate token length via capped character length of state + options (plus slight noise for variety)
    keyed = sorted(
        examples,
        key=lambda ex: min(len(ex["state"]), 4500) + sum(len(o) for o in ex["options"]) + rng.randint(0, 120),
    )
    batches = [keyed[i : i + batch_size] for i in range(0, len(keyed), batch_size)]
    rng.shuffle(batches)
    return batches


def compute_batch_loss_and_hits(
    model,
    batch_examples: List[dict],
    tokenizer,
    token_ids: List[int],
    pad_token_id: int,
    shuffle_options: bool,
    rng: random.Random,
    max_train_tokens: int = MAX_TRAIN_TOKENS,
) -> Tuple[Optional[torch.Tensor], int, int]:
    encoded = []
    for ex in batch_examples:
        item = encode_decision_item(
            ex,
            tokenizer,
            token_ids,
            shuffle_options=shuffle_options,
            rng=rng,
            max_train_tokens=max_train_tokens,
        )
        if item is not None:
            encoded.append(item)
    if not encoded:
        return None, 0, 0

    input_ids, attn_mask, opt_ids_list, targets_list = collate_left_padded(encoded, pad_token_id)
    input_ids = input_ids.to("cuda")
    attn_mask = attn_mask.to("cuda")

    last_logits = model(
        input_ids=input_ids,
        attention_mask=attn_mask,
        use_cache=False,
        logits_to_keep=1,
    ).logits[:, -1, :]

    losses = []
    hits = 0
    for i, (opt_ids, target) in enumerate(zip(opt_ids_list, targets_list)):
        opt_logits = last_logits[i, opt_ids].float()
        t_cuda = target.to("cuda")
        loss_i = -(t_cuda * torch.log_softmax(opt_logits, dim=-1)).sum()
        losses.append(loss_i)
        pred_idx = int(torch.argmax(opt_logits).item())
        if target[pred_idx].item() > 0:
            hits += 1

    return torch.stack(losses).mean(), hits, len(encoded)


def verify_left_padding_equivalence(
    model,
    sample_examples: List[dict],
    tokenizer,
    token_ids: List[int],
    pad_token_id: int,
    rng: random.Random,
    max_train_tokens: int = MAX_TRAIN_TOKENS,
) -> Tuple[bool, float]:
    """Compares padded batch_size=4 last-token option logits vs unpadded batch_size=1 logits."""
    encoded = []
    for ex in sample_examples[:4]:
        item = encode_decision_item(
            ex,
            tokenizer,
            token_ids,
            shuffle_options=False,
            rng=rng,
            max_train_tokens=max_train_tokens,
        )
        if item is not None:
            encoded.append(item)
    if len(encoded) < 2:
        return True, 0.0

    model.eval()
    with torch.inference_mode():
        # Unpadded batch_size=1 reference
        single_logits = []
        for ids, opt_ids, _ in encoded:
            inp = torch.tensor([ids], dtype=torch.long, device="cuda")
            mask = torch.ones_like(inp)
            lg = model(input_ids=inp, attention_mask=mask, use_cache=False, logits_to_keep=1).logits[0, -1, opt_ids].float().cpu()
            single_logits.append(lg)

        # Left-padded batch
        b_inp, b_mask, b_opts, _ = collate_left_padded(encoded, pad_token_id)
        b_out = model(
            input_ids=b_inp.to("cuda"),
            attention_mask=b_mask.to("cuda"),
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1, :]

        max_diff = 0.0
        for i, opt_ids in enumerate(b_opts):
            batched_lg = b_out[i, opt_ids].float().cpu()
            diff = float((batched_lg - single_logits[i]).abs().max().item())
            max_diff = max(max_diff, diff)

    model.train()
    return (max_diff <= 0.15), max_diff


def evaluate_val(
    model,
    val_examples: List[dict],
    tokenizer,
    token_ids: List[int],
    pad_token_id: int,
    batch_size: int,
    rng: random.Random,
    max_train_tokens: int = MAX_TRAIN_TOKENS,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_hits = 0
    total_used = 0
    batches = make_length_bucketed_batches(val_examples, batch_size=batch_size, rng=random.Random(42))
    with torch.inference_mode():
        for batch in batches:
            loss, hits, used = compute_batch_loss_and_hits(
                model,
                batch,
                tokenizer,
                token_ids,
                pad_token_id,
                shuffle_options=False,
                rng=rng,
                max_train_tokens=max_train_tokens,
            )
            if loss is not None:
                total_loss += float(loss.item()) * used
                total_hits += hits
                total_used += used
    model.train()
    return (total_loss / max(total_used, 1)), (total_hits / max(total_used, 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--use-raw-hierarchy", action="store_true")
    parser.add_argument("--task-mode", choices=["both", "fields", "hierarchy"], default="both")
    parser.add_argument("--output-dir", type=Path, default=ADAPTER_OUT_DIR)
    parser.add_argument("--max-train-tokens", type=int, default=MAX_TRAIN_TOKENS)
    args = parser.parse_args()

    set_seed(args.seed)
    rng = random.Random(args.seed)

    aug_records = json.loads(AUG_DATASET_PATH.read_text(encoding="utf-8"))
    fields_records = json.loads(FIELDS_TRAIN_PATH.read_text(encoding="utf-8"))["appeals"]
    fields_cfg = json.loads(FIELDS_CONFIG_PATH.read_text(encoding="utf-8"))
    cats_l2 = json.loads(CATS_L2_PATH.read_text(encoding="utf-8"))["categories"]
    cats_l3 = json.loads(CATS_L3_PATH.read_text(encoding="utf-8"))["categories"]
    cats_l4 = json.loads(CATS_L4_PATH.read_text(encoding="utf-8"))["categories"]
    name_by_l2 = {c["code"]: c["name"] for c in cats_l2}

    test_cat_items = json.loads(TEST_CATS_PATH.read_text(encoding="utf-8"))["appeals"]
    test_field_items = json.loads(TARGET_FIELDS_PATH.read_text(encoding="utf-8"))["appeals"]
    test_fnames = {
        str(x.get("file_name", "")).strip()
        for x in (test_cat_items + test_field_items)
        if str(x.get("file_name", "")).strip()
    }
    train_fnames = {
        str(x.get("file_name", "")).strip()
        for x in (aug_records + fields_records)
        if str(x.get("file_name", "")).strip()
    }
    overlap = train_fnames & test_fnames
    assert not overlap, f"Train/test file_name leakage detected: {len(overlap)} files"
    print(f"Verified train/test file_name overlap: {len(overlap)}", flush=True)

    raw_text_by_file: Optional[Dict[str, str]] = None
    if args.use_raw_hierarchy:
        raw_1340_items = json.loads(RAW_APPEALS_1340_PATH.read_text(encoding="utf-8"))["appeals"]
        raw_text_by_file = {
            str(x.get("file_name", "")).strip(): str(x.get("text", "")).strip()
            for x in raw_1340_items
            if str(x.get("file_name", "")).strip() and str(x.get("text", "")).strip()
        }

    # Leak-free split: share the 5% real file_names between aug_records and fields_records
    real_fnames = sorted(
        {str(r.get("file_name", "")).strip() for r in fields_records if str(r.get("file_name", "")).strip()}
    )
    real_fname_set = set(real_fnames)
    rng.shuffle(real_fnames)
    val_real_n = max(1, int(len(real_fnames) * 0.05))
    val_real_fnames = set(real_fnames[:val_real_n])

    aug_real_val = [r for r in aug_records if str(r.get("file_name", "")).strip() in val_real_fnames]
    aug_real_train = [
        r
        for r in aug_records
        if str(r.get("file_name", "")).strip() in real_fname_set
        and str(r.get("file_name", "")).strip() not in val_real_fnames
    ]
    aug_synth = [r for r in aug_records if str(r.get("file_name", "")).strip() not in real_fname_set]
    rng.shuffle(aug_synth)
    val_synth_n = max(1, int(len(aug_synth) * 0.05))
    val_aug = aug_real_val + aug_synth[:val_synth_n]
    train_aug = aug_real_train + aug_synth[val_synth_n:]

    val_fld = [r for r in fields_records if str(r.get("file_name", "")).strip() in val_real_fnames]
    train_fld = [r for r in fields_records if str(r.get("file_name", "")).strip() not in val_real_fnames]

    use_hier = args.task_mode in ("both", "hierarchy")
    use_fields = args.task_mode in ("both", "fields")
    field_caps = SPECIALIZED_FIELD_CAP_BY_NAME if args.task_mode == "fields" else FIELD_CAP_BY_NAME
    field_rare_floor = 16 if args.task_mode == "fields" else 25

    if use_hier:
        train_hier, tr_raw_recs, tr_sum_recs = build_hierarchy_examples(
            train_aug, cats_l2, cats_l3, cats_l4, name_by_l2, raw_text_by_file=raw_text_by_file
        )
        val_hier, va_raw_recs, va_sum_recs = build_hierarchy_examples(
            val_aug, cats_l2, cats_l3, cats_l4, name_by_l2, raw_text_by_file=raw_text_by_file
        )
    else:
        train_hier, tr_raw_recs, tr_sum_recs = [], 0, 0
        val_hier, va_raw_recs, va_sum_recs = [], 0, 0

    if use_fields:
        val_fields = build_balanced_field_examples(val_fld, fields_cfg, is_train=False, rng=rng)
        train_fields_preview = build_balanced_field_examples(
            train_fld,
            fields_cfg,
            is_train=True,
            rng=rng,
            cap_by_name=field_caps,
            rare_floor=field_rare_floor,
        )
    else:
        val_fields = []
        train_fields_preview = []

    if args.task_mode == "fields":
        val_examples = val_fields if len(val_fields) <= 500 else rng.sample(val_fields, 500)
    else:
        val_examples = val_hier + val_fields
        if len(val_examples) > 400:
            val_examples = rng.sample(val_examples, 400)

    task_counts = defaultdict(int)
    for ex in train_hier:
        task_counts[ex["task"]] += 1
    est_epoch_examples = len(train_hier) + len(train_fields_preview)
    if use_hier:
        print(
            f"Hierarchy source records: total raw={tr_raw_recs + va_raw_recs} (train={tr_raw_recs}, val={va_raw_recs}), "
            f"summary={tr_sum_recs + va_sum_recs} (train={tr_sum_recs}, val={va_sum_recs})",
            flush=True,
        )
    print(
        f"Task mode={args.task_mode} | Train hierarchy: {len(train_hier)} (L2={task_counts['L2']}, L3={task_counts['L3']}, L4={task_counts['L4']}) | "
        f"Balanced fields: {len(train_fields_preview)} | Total/epoch: ~{est_epoch_examples} | "
        f"max_train_tokens={args.max_train_tokens}",
        flush=True,
    )
    print(f"Val examples: {len(val_examples)} | output_dir={args.output_dir}", flush=True)

    local_profile = Path(MODEL_ID) / "new256-profile.json"
    token_ids: List[int] = json.loads(local_profile.read_text(encoding="utf-8"))["token_ids"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_token_id = int(tokenizer.pad_token_id)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print(f"Loading {MODEL_ID} in 4-bit NF4 (grad_ckpt={not args.no_grad_ckpt})...")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="cuda",
        use_kernels=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=(not args.no_grad_ckpt),
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    batch_size = args.batch_size
    grad_accum = args.grad_accum

    # Verify left-padding equivalence on mixed lengths
    combined_preview = train_hier + train_fields_preview
    if batch_size > 1 and len(combined_preview) >= 2:
        pad_sample = rng.sample(combined_preview, min(4, len(combined_preview)))
        pad_ok, max_diff = verify_left_padding_equivalence(
            model,
            pad_sample,
            tokenizer,
            token_ids,
            pad_token_id,
            rng,
            max_train_tokens=args.max_train_tokens,
        )
        print(f"Left-padding equivalence check (bs={batch_size}): ok={pad_ok}, max_logit_diff={max_diff:.5f}", flush=True)
        if not pad_ok:
            print("[WARN] Left-padding logit diff > 0.15; falling back to batch_size=1.")
            batch_size = 1
            grad_accum = 16

    try:
        optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.01)
    except Exception:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    est_batches_per_ep = math.ceil(est_epoch_examples / batch_size)
    total_optim_steps = max(1, math.ceil((est_batches_per_ep * args.epochs) / grad_accum))
    warmup_steps = max(1, int(total_optim_steps * 0.05))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_optim_steps)

    if args.smoke_test:
        if args.task_mode == "both":
            smoke_pool = rng.sample(train_hier, min(16, len(train_hier))) + rng.sample(
                train_fields_preview, min(16, len(train_fields_preview))
            )
        elif args.task_mode == "fields":
            smoke_pool = rng.sample(train_fields_preview, min(32, len(train_fields_preview)))
        else:
            smoke_pool = rng.sample(train_hier, min(32, len(train_hier)))
        smoke_batches = make_length_bucketed_batches(smoke_pool, batch_size=batch_size, rng=rng)
        if batch_size == 1:
            smoke_batches = smoke_batches[:16]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        used_ex = 0
        for b_idx, batch in enumerate(smoke_batches, start=1):
            loss, _, used = compute_batch_loss_and_hits(
                model,
                batch,
                tokenizer,
                token_ids,
                pad_token_id,
                shuffle_options=True,
                rng=rng,
                max_train_tokens=args.max_train_tokens,
            )
            if loss is None:
                continue
            (loss / grad_accum).backward()
            losses.append(float(loss.item()))
            used_ex += used
            if b_idx % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        if len(smoke_batches) % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        ex_per_sec = used_ex / max(dt, 1e-6)
        eta_1ep_min = (est_epoch_examples / max(ex_per_sec, 1e-6)) / 60.0
        print(
            f"SMOKE TEST OK | bs={batch_size} | examples={used_ex} | avg_loss={sum(losses)/len(losses):.4f} | "
            f"time={dt:.2f}s ({ex_per_sec:.2f} ex/s) | peak_VRAM={peak_gb:.2f} GB | "
            f"est_1_epoch={eta_1ep_min:.1f} min | est_{args.epochs}_epochs={eta_1ep_min * args.epochs:.1f} min"
        )
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    global_batches = 0

    for epoch in range(1, args.epochs + 1):
        epoch_fields = (
            build_balanced_field_examples(
                train_fld,
                fields_cfg,
                is_train=True,
                rng=rng,
                cap_by_name=field_caps,
                rare_floor=field_rare_floor,
            )
            if use_fields
            else []
        )
        epoch_examples = list(train_hier) + epoch_fields
        epoch_batches = make_length_bucketed_batches(epoch_examples, batch_size=batch_size, rng=rng)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_ex = 0
        t_ep = time.perf_counter()

        for b_idx, batch in enumerate(epoch_batches, start=1):
            loss, _, used = compute_batch_loss_and_hits(
                model,
                batch,
                tokenizer,
                token_ids,
                pad_token_id,
                shuffle_options=True,
                rng=rng,
                max_train_tokens=args.max_train_tokens,
            )
            if loss is None:
                continue
            (loss / grad_accum).backward()
            running_loss += float(loss.item()) * used
            running_ex += used
            global_batches += 1

            if global_batches % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if b_idx % 125 == 0:
                dt_now = time.perf_counter() - t_ep
                done_ex = b_idx * batch_size
                rate = done_ex / max(dt_now, 1e-6)
                eta_min = max(0, len(epoch_examples) - done_ex) / max(rate, 1e-6) / 60.0
                print(
                    f"  Epoch {epoch}/{args.epochs} [batch {b_idx}/{len(epoch_batches)}] | "
                    f"loss={running_loss / max(running_ex, 1):.4f} | {rate:.2f} ex/s | ETA={eta_min:.1f}m",
                    flush=True,
                )
                running_loss = 0.0
                running_ex = 0

            if args.max_steps and global_batches >= args.max_steps:
                break

        if global_batches % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        val_loss, val_acc = evaluate_val(
            model,
            val_examples,
            tokenizer,
            token_ids,
            pad_token_id,
            batch_size,
            rng,
            max_train_tokens=args.max_train_tokens,
        )
        ep_min = (time.perf_counter() - t_ep) / 60.0
        print(f"Epoch {epoch} finished in {ep_min:.1f}m | val_loss={val_loss:.4f} | val_top1_acc={val_acc:.4f}", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))
            print(f"  [SAVED] Best LoRA adapter -> {output_dir} (val_loss={best_val_loss:.4f})", flush=True)

        if args.max_steps and global_batches >= args.max_steps:
            break


if __name__ == "__main__":
    main()
