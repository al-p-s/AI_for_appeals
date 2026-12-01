import argparse
import json
from pathlib import Path

from src.appeal_processor.pipeline.summarizer import summarize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_INPUT_PATH = DATA_DIR / "sets_to_learn" / "appeals_w_cats" / "appeals_w_cats_1340.json"
DEFAULT_OUTPUT_PATH = DATA_DIR / "sets_to_learn" / "dataset_hier.json"
CATS_L2_PATH = DATA_DIR / "classifier" / "cats2.json"
CATS_L3_PATH = DATA_DIR / "classifier" / "cats3.json"
CATS_L4_PATH = DATA_DIR / "classifier" / "cats4.json"


def get_prefix(code: str, level: int) -> str:
    parts = code.split(".")
    return ".".join(parts[:level] + ["0000"] * (4 - level))


def children(cats, parent_code, level):
    prefix = ".".join(parent_code.split(".")[:level])
    return [c for c in cats if c["code"].startswith(prefix + ".")]


def build_dataset(input_path: Path, output_path: Path, limit: int | None = None):
    with open(input_path, encoding="utf-8") as f:
        appeals = json.load(f)["appeals"]

    with open(CATS_L2_PATH, encoding="utf-8") as f:
        cats_l2 = json.load(f)["categories"]
    with open(CATS_L3_PATH, encoding="utf-8") as f:
        cats_l3 = json.load(f)["categories"]
    with open(CATS_L4_PATH, encoding="utf-8") as f:
        cats_l4 = json.load(f)["categories"]

    name_l2 = {c["code"]: c["name"] for c in cats_l2}
    name_l3 = {c["code"]: c["name"] for c in cats_l3}
    name_l4 = {c["code"]: c["name"] for c in cats_l4}

    if limit:
        appeals = appeals[:limit]

    dataset = []
    for i, appeal in enumerate(appeals):
        file_name = appeal["file_name"]
        text = appeal.get("text", "").strip()
        if not text:
            print(f"[{i + 1}] {file_name} — нет текста, пропуск")
            continue

        true_codes = [cat.split(" ")[0] for cat in appeal["categories"]]
        true_l2_codes = list({get_prefix(c, 2) for c in true_codes})
        true_l3_codes = list({get_prefix(c, 3) for c in true_codes})
        true_l4_codes = true_codes  # уже листы

        # true_l2/l3/l4 — массивы строк "КОД НАЗВАНИЕ"
        true_l2 = [f"{c} {name_l2.get(c, '')}".strip() for c in true_l2_codes]
        true_l3 = [f"{c} {name_l3.get(c, '')}".strip() for c in true_l3_codes]
        true_l4 = [f"{c} {name_l4.get(c, '')}".strip() for c in true_l4_codes]

        candidates_l3 = {l2c: children(cats_l3, l2c, 2) for l2c in true_l2_codes}
        candidates_l4 = {l3c: children(cats_l4, l3c, 3) for l3c in true_l3_codes}

        print(f"[{i + 1}/{len(appeals)}] {file_name} → суммаризация (Qwen)...")
        summary = summarize(text)
        print(f"  {summary}")

        dataset.append({
            "file_name": file_name,
            "summary": summary,
            "true_l2": true_l2,
            "true_l3": true_l3,
            "true_l4": true_l4,
            "candidates_l3": candidates_l3,
            "candidates_l4": candidates_l4,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    print(f"\nГотово. Записей: {len(dataset)} → {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Build hierarchical L2/L3/L4 dataset with Qwen summaries")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="Input appeals_w_cats JSON")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output hierarchical dataset JSON")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of appeals")
    args = parser.parse_args()
    build_dataset(args.input, args.output, limit=args.limit)


if __name__ == "__main__":
    main()
