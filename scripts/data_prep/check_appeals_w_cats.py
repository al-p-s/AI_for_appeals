import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_PATH = DATA_DIR / "sets_to_learn" / "appeals_w_cats" / "appeals_w_cats_1340.json"


def find_problematic_appeals(data: Dict[str, Any]) -> List[str]:
    problematic = []
    pattern = re.compile(r'^(\d+)\.(\d+)\.(\d+)\.(\d+)(?:\s|$)')

    for appeal in data.get("appeals", []):
        file_name = appeal.get("file_name")
        categories = appeal.get("categories", [])

        if not isinstance(categories, list):
            continue

        # Проверка на дубликаты
        if len(categories) != len(set(categories)):
            problematic.append(file_name)
            continue

        # Проверка формата каждой категории
        has_format_issue = False
        for cat in categories:
            match = pattern.match(cat)
            if not match or match.group(4) == "0000":
                has_format_issue = True
                break

        if has_format_issue:
            problematic.append(file_name)

    return problematic


if __name__ == "__main__":
    file_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Файл не найден: {file_path}")
        sys.exit(1)

    bad_files = find_problematic_appeals(data)

    if bad_files:
        print("Обращения с проблемами в категориях:")
        for fname in bad_files:
            print(fname)
    else:
        print("Проблемных обращений не найдено.")
