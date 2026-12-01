import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

PATH_1 = DATA_DIR / "sets_to_learn" / "appeals_w_cats" / "appeals_w_cats_1340.json"
PATH_2 = DATA_DIR / "sets_to_learn" / "appeals_w_cats" / "appeals_w_cats_new.json"
OUTPUT_PATH = DATA_DIR / "sets_to_learn" / "appeals_w_cats" / "appeals_w_cats_merged.json"


def main():
    with open(PATH_1, "r", encoding="utf-8") as f:
        data1 = json.load(f)

    with open(PATH_2, "r", encoding="utf-8") as f:
        data2 = json.load(f)

    merged = {"appeals": data1["appeals"] + data2["appeals"]}

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"Сохранено → {OUTPUT_PATH} ({len(merged['appeals'])} записей)")


if __name__ == "__main__":
    main()
