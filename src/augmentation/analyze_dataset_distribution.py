import json
from collections import Counter
from datetime import datetime
from pathlib import Path

# Paths
EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = EXPERIMENT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = DATA_DIR / "sets_to_learn" / "dataset_1340_G.json"
CATS2_PATH = DATA_DIR / "classifier" / "cats2.json"
CATS3_PATH = DATA_DIR / "classifier" / "cats3.json"
CATS4_PATH = DATA_DIR / "classifier" / "cats4.json"


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def parse_code(code_str: str) -> str:
    return code_str.split(" ", 1)[0].strip()


def analyze_level(records, taxonomy_cats, level_key: str, level_name: str):
    all_taxonomy_codes = {c["code"]: c["name"] for c in taxonomy_cats}
    total_tax_count = len(all_taxonomy_codes)

    counter = Counter()
    multi_label_records = 0
    total_samples = len(records)

    for r in records:
        labels = r.get(level_key, [])
        if len(labels) > 1:
            multi_label_records += 1
        for lbl in labels:
            code = parse_code(lbl)
            counter[code] += 1

    represented_codes = set(counter.keys())
    missing_codes = set(all_taxonomy_codes.keys()) - represented_codes

    zero_count = len(missing_codes)
    one_count = sum(1 for c in counter if counter[c] == 1)
    two_count = sum(1 for c in counter if counter[c] == 2)
    rare_count = sum(1 for c in counter if 1 <= counter[c] < 3)
    good_count = sum(1 for c in counter if counter[c] >= 3)

    counts_list = [counter[c] for c in all_taxonomy_codes]
    counts_sorted = sorted(counter.items(), key=lambda x: x[1], reverse=True)

    top_10 = [
        {"code": code, "name": all_taxonomy_codes.get(code, "Unknown"), "count": cnt}
        for code, cnt in counts_sorted[:10]
    ]

    rare_list = [
        {"code": code, "name": all_taxonomy_codes.get(code, "Unknown"), "count": counter[code]}
        for code in represented_codes if counter[code] < 3
    ]

    zero_list = [
        {"code": code, "name": all_taxonomy_codes[code], "count": 0}
        for code in sorted(missing_codes)
    ]

    return {
        "level_name": level_name,
        "taxonomy_total": total_tax_count,
        "represented_in_dataset": len(represented_codes),
        "zero_examples_count": zero_count,
        "zero_examples_pct": round(zero_count / total_tax_count * 100, 2),
        "one_example_count": one_count,
        "two_examples_count": two_count,
        "rare_under_3_count": rare_count,
        "rare_under_3_pct": round(rare_count / total_tax_count * 100, 2),
        "sufficient_ge_3_count": good_count,
        "sufficient_ge_3_pct": round(good_count / total_tax_count * 100, 2),
        "multi_label_records": multi_label_records,
        "multi_label_pct": round(multi_label_records / total_samples * 100, 2),
        "top_10": top_10,
        "rare_list": rare_list,
        "zero_list": zero_list,
    }


def generate_markdown_report(report_data: dict, out_path: Path):
    lines = [
        "# Отчет об анализе распределения классов и дисбаланса датасета",
        f"*Дата генерации:* {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"*Датасет:* `dataset_1340_G.json` (Всего записей: {report_data['total_records']})",
        "",
        "---",
        "",
        "## 1. Сводная статистика дисбаланса по уровням классификатора",
        "",
        "| Уровень | Всего классов в таксономии | В датасете (>=1) | 0 примеров (Zero-shot) | Редкие (1-2 примера) | Достаточные (>=3) |",
        "|---|---|---|---|---|---|",
    ]

    for lvl in ["L2", "L3", "L4"]:
        s = report_data["levels"][lvl]
        lines.append(
            f"| **{lvl}** | {s['taxonomy_total']} | {s['represented_in_dataset']} ({round(s['represented_in_dataset']/s['taxonomy_total']*100,1)}%) | "
            f"**{s['zero_examples_count']}** ({s['zero_examples_pct']}%) | **{s['rare_under_3_count']}** ({s['rare_under_3_pct']}%) | "
            f"{s['sufficient_ge_3_count']} ({s['sufficient_ge_3_pct']}%) |"
        )

    lines.extend([
        "",
        "> [!IMPORTANT]",
        "> **Ключевой научный вывод для ВКР и исследования по HPC:**",
        f"> В уровне **L4** (конечные статьи классификатора) из **{report_data['levels']['L4']['taxonomy_total']}** статей таксономии "
        f"в датасете **полностью отсутствуют {report_data['levels']['L4']['zero_examples_count']} классов ({report_data['levels']['L4']['zero_examples_pct']}%)**, "
        f"а еще **{report_data['levels']['L4']['rare_under_3_count']} классов ({report_data['levels']['L4']['rare_under_3_pct']}%)** представлены всего 1–2 примерами. "
        "> Это экспериментально доказывает критическую необходимость **аугментации синтетическими данными (Этап 3)** "
        "> для устранения проблемы «длинного хвоста» (Long-tail problem).",
        "",
        "---",
        "",
        "## 2. Топ-5 наиболее частых категорий по уровням",
        "",
    ])

    for lvl in ["L2", "L3", "L4"]:
        lines.append(f"### Уровень {lvl}")
        lines.append("| Код | Наименование | Примеров в датасете |")
        lines.append("|---|---|---|")
        for item in report_data["levels"][lvl]["top_10"][:5]:
            lines.append(f"| `{item['code']}` | {item['name']} | {item['count']} |")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 3. Обоснование этапа синтеза данных (Roadmap Stage 3)",
        "Для достижения высокого обобщающего качества классификатора KERYX при переносе на суперкомпьютер "
        "требуется сгенерировать синтетические обращения для:",
        f"1. **{report_data['levels']['L4']['zero_examples_count']}** отсутствующих классов L4 (Zero-shot подмножество);",
        f"2. **{report_data['levels']['L4']['rare_under_3_count']}** редких классов L4 (доведение числа примеров минимум до 3–5).",
        "",
        f"Целевой список классов сохранен в: `target_classes_for_synthesis.json`.",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    print("=" * 70)
    print("АНАЛИЗ РАСПРЕДЕЛЕНИЯ КЛАССОВ В dataset_1340_G.json")
    print("=" * 70)

    records = load_json(DATASET_PATH)
    cats2 = load_json(CATS2_PATH)["categories"]
    cats3 = load_json(CATS3_PATH)["categories"]
    cats4 = load_json(CATS4_PATH)["categories"]

    l2_stat = analyze_level(records, cats2, "true_l2", "L2")
    l3_stat = analyze_level(records, cats3, "true_l3", "L3")
    l4_stat = analyze_level(records, cats4, "true_l4", "L4")

    report_data = {
        "timestamp": datetime.now().isoformat(),
        "total_records": len(records),
        "levels": {
            "L2": l2_stat,
            "L3": l3_stat,
            "L4": l4_stat,
        },
    }

    # Сохраняем полный JSON отчет
    report_json_path = RESULTS_DIR / "dataset_distribution_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    # Сохраняем целевой список для генератора синтетики
    target_synthesis = {
        "description": "Целевые классы L4 для генерации синтетических данных (0 примеров или <3)",
        "zero_examples_l4": l4_stat["zero_list"],
        "rare_examples_l4": l4_stat["rare_list"],
        "summary": {
            "zero_count": l4_stat["zero_examples_count"],
            "rare_count": l4_stat["rare_under_3_count"],
            "total_target_classes": l4_stat["zero_examples_count"] + l4_stat["rare_under_3_count"],
        },
    }
    synthesis_targets_path = RESULTS_DIR / "target_classes_for_synthesis.json"
    with open(synthesis_targets_path, "w", encoding="utf-8") as f:
        json.dump(target_synthesis, f, ensure_ascii=False, indent=2)

    # Сохраняем Markdown отчет
    report_md_path = RESULTS_DIR / "DATASET_IMBALANCE_REPORT.md"
    generate_markdown_report(report_data, report_md_path)

    print(f"\n[+] Всего записей в датасете: {len(records)}")
    print(f"L2: Всего {l2_stat['taxonomy_total']} | В датасете: {l2_stat['represented_in_dataset']} | 0 примеров: {l2_stat['zero_examples_count']}")
    print(f"L3: Всего {l3_stat['taxonomy_total']} | В датасете: {l3_stat['represented_in_dataset']} | 0 примеров: {l3_stat['zero_examples_count']} | Редких (<3): {l3_stat['rare_under_3_count']}")
    print(f"L4: Всего {l4_stat['taxonomy_total']} | В датасете: {l4_stat['represented_in_dataset']} | 0 примеров: {l4_stat['zero_examples_count']} ({l4_stat['zero_examples_pct']}%) | Редких (<3): {l4_stat['rare_under_3_count']} ({l4_stat['rare_under_3_pct']}%)")
    print(f"\n[+] Отчеты сохранены:")
    print(f"    - {report_json_path}")
    print(f"    - {report_md_path}")
    print(f"    - {synthesis_targets_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()

