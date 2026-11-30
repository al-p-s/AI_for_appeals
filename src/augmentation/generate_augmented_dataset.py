"""Full-scale Synthetic Dataset Generation using local Qwen 3.5 9B via LM Studio.

- Targets:
  1. All 1,004 zero-shot L4 classes (1 single-label example each)
  2. 80 rare L4 classes with count == 1 (1 single-label example each)
  3. 502 multi-label pairs covering zero-shot / rare classes (grouped semantically by L3/L2)
- Total target: ~1,586 synthetic appeals
- Mix of 5 realistic personas / writing styles:
  * 30% Conversational / Emotional (бытовая житейская жалоба, "устали терпеть", отписки)
  * 25% Social Status (пенсионер, многодетная мать, ветеран, инвалид)
  * 20% Short Factual (адрес в Челябинске, конкретная поломка / запрос)
  * 15% Formal Legal (деловой заявитель / предприниматель / ссылка на нормы)
  * 10% Collective (жильцы дома, родители, инициативная группа)
- Features:
  * Crash-proof checkpointing every 25 samples
  * Resume from checkpoint support
  * Automatic schema alignment with dataset_1340_G.json
  * Automated merge into data/sets_to_learn/dataset_augmented.json
"""

import json
import os
import random
import sys
import time
from pathlib import Path
import requests

# Fix stdout encoding for Windows console
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Paths
EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = EXPERIMENT_DIR / "results"

ORIGINAL_DATASET_PATH = DATA_DIR / "sets_to_learn" / "dataset_1340_G.json"
AUGMENTED_DATASET_PATH = DATA_DIR / "sets_to_learn" / "dataset_augmented.json"
CHECKPOINT_PATH = RESULTS_DIR / "synthetic_checkpoint.json"
FINAL_SYNTHETIC_PATH = RESULTS_DIR / "synthetic_appeals_full.json"
REPORT_PATH = RESULTS_DIR / "AUGMENTED_DATASET_REPORT.md"

LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL_NAME = "qwen/qwen3.5-9b"

# Load taxonomy
cats2 = json.load(open(DATA_DIR / "classifier" / "cats2.json", encoding="utf-8"))["categories"]
cats3 = json.load(open(DATA_DIR / "classifier" / "cats3.json", encoding="utf-8"))["categories"]
cats4 = json.load(open(DATA_DIR / "classifier" / "cats4.json", encoding="utf-8"))["categories"]

cats2_by_code = {c["code"]: c["name"] for c in cats2}
cats3_by_code = {c["code"]: c["name"] for c in cats3}
cats4_by_code = {c["code"]: c["name"] for c in cats4}

# Style profiles
STYLES = [
    {
        "id": "conversational_emotional",
        "weight": 0.30,
        "name": "Разговорно-эмоциональный (житейская жалоба)",
        "instruction": (
            "Напиши обращение живым, эмоциональным языком жителя, уставшего от проблемы. "
            "Используй разговорные бытовые обороты и конкретные детали (например: 'устали обивать пороги', "
            "'только шлют отписки', 'в доме сырость и холод', 'невозможно терпеть', 'обещают годами'). "
            "Обязательно упомяни г. Челябинск или Челябинскую область."
        ),
    },
    {
        "id": "social_status",
        "weight": 0.25,
        "name": "Социальный статус (пенсионер, многодетные, инвалид)",
        "instruction": (
            "Оформи от лица социально уязвимого гражданина (одинокая пенсионерка, мать троих детей, "
            "инвалид II группы или ветеран труда из Челябинска/области). Отрази личные трудности, "
            "тяжелое финансовое или физическое положение и просьбу о помощи/защите прав."
        ),
    },
    {
        "id": "short_factual",
        "weight": 0.20,
        "name": "Краткий фактологический (бытовой сигнал с адресом)",
        "instruction": (
            "Сделай краткое, лаконичное обращение с конкретными фактами (улица в Челябинске, номер дома, "
            "суть поломки или прямой запрос информации). Без лишних формальностей, четко суть проблемы."
        ),
    },
    {
        "id": "formal_legal",
        "weight": 0.15,
        "name": "Деловой / юридический (официальный заявитель)",
        "instruction": (
            "Сделай строгое деловое обращение с юридической лексикой от лица гражданина или предпринимателя "
            "Челябинской области, требующего проведения официальной проверки и устранения нарушений закона."
        ),
    },
    {
        "id": "collective",
        "weight": 0.10,
        "name": "Коллективное обращение (жильцы дома, родители)",
        "instruction": (
            "Оформи как коллективную жалобу группы граждан (жильцы многоквартирного дома в Челябинске, "
            "родители школьников или инициативная группа поселка). Отрази масштаб проблемы, затрагивающей множество людей."
        ),
    },
]

STYLE_CHOICES = [s["id"] for s in STYLES]
STYLE_WEIGHTS = [s["weight"] for s in STYLES]
STYLE_BY_ID = {s["id"]: s for s in STYLES}

PROMPT_SINGLE = """Ты составляешь краткую суть (summary) обращения жителя по заданной тематической статье классификатора обращений граждан Администрации Президента РФ.

Классификация:
- Раздел (L2): {l2_name}
- Подтема (L3): {l3_name}
- Статья вопроса (L4): {l4_name} (код {l4_code})

СТИЛЬ И ТОНАЛЬНОСТЬ:
{style_instruction}

ТРЕБОВАНИЯ К ТЕКСТУ СУТИ ОБРАЩЕНИЯ:
1. Объем: строго 2–3 предложения (35–55 слов) от третьего лица.
2. Содержание: смоделируй правдоподобную жизненную ситуацию жителя в Челябинске или Челябинской области, которая ТОЧНО и ОДНОЗНАЧНО относится к указанной статье L4. Укажи конкретные детали ситуации и четкое требование или просьбу заявителя.
3. ФОРМАТ ВЫВОДА: Верни ТОЛЬКО текст сути обращения. Никаких кавычек, предисловий, пояснений и мета-комментариев.
"""

PROMPT_MULTI = """Ты составляешь краткую суть (summary) комплексного обращения жителя, в котором ОДНОВРЕМЕННО затрагиваются ДВЕ проблемы из классификатора обращений граждан Администрации Президента РФ.

Первая проблема (L4): {l4_1_name} (код {l4_1_code}, Раздел: {l2_1_name} → {l3_1_name})
Вторая проблема (L4): {l4_2_name} (код {l4_2_code}, Раздел: {l2_2_name} → {l3_2_name})

СТИЛЬ И ТОНАЛЬНОСТЬ:
{style_instruction}

ТРЕБОВАНИЯ К ТЕКСТУ СУТИ ОБРАЩЕНИЯ:
1. Объем: строго 2–4 предложения (40–65 слов) от третьего лица.
2. Содержание: смоделируй единую реалистичную жизненную ситуацию жителя в Челябинске или Челябинской области, где обе проблемы логически переплетены в одном обращении. Обе темы L4 должны быть чётко и явно отражены в тексте ситуации.
3. ФОРМАТ ВЫВОДА: Верни ТОЛЬКО текст сути обращения. Никаких кавычек, предисловий, пояснений и мета-комментариев.
"""


def get_l3_candidates(l2_code: str):
    prefix = ".".join(l2_code.split(".")[:2])
    return [c for c in cats3 if c["code"].startswith(prefix + ".")]


def get_l4_candidates(l3_code: str):
    prefix = ".".join(l3_code.split(".")[:3])
    return [c for c in cats4 if c["code"].startswith(prefix + ".")]


def get_parents(l4_code: str):
    l3_code = ".".join(l4_code.split(".")[:3]) + ".0000"
    l2_code = ".".join(l4_code.split(".")[:2]) + ".0000.0000"
    return l2_code, l3_code


def call_qwen(prompt: str, retries: int = 3) -> str:
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "</think>\n"}
        ],
        "temperature": 0.55,
        "max_tokens": 300,
        "stream": False,
    }
    for attempt in range(retries):
        try:
            resp = requests.post(LM_STUDIO_URL, json=payload, timeout=45)
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            if text.startswith('"') and text.endswith('"'):
                text = text[1:-1].strip()
            # If text has valid word length
            words = text.split()
            if len(words) >= 15:
                return text
            time.sleep(1)
        except Exception as e:
            if attempt == retries - 1:
                raise e
            time.sleep(2 ** attempt)
    return text


def build_single_appeal(l4_code: str, style_id: str, idx: int) -> dict:
    l2_code, l3_code = get_parents(l4_code)
    l2_name = cats2_by_code.get(l2_code, "")
    l3_name = cats3_by_code.get(l3_code, "")
    l4_name = cats4_by_code.get(l4_code, "")
    style = STYLE_BY_ID[style_id]

    prompt = PROMPT_SINGLE.format(
        l2_name=l2_name,
        l3_name=l3_name,
        l4_name=l4_name,
        l4_code=l4_code,
        style_instruction=style["instruction"]
    )

    summary = call_qwen(prompt)

    return {
        "file_name": f"synth_single_{l4_code.replace('.', '_')}_{idx:04d}",
        "summary": summary,
        "true_l2": [f"{l2_code} {l2_name}"],
        "true_l3": [f"{l3_code} {l3_name}"],
        "true_l4": [f"{l4_code} {l4_name}"],
        "candidates_l3": {
            l2_code: get_l3_candidates(l2_code)
        },
        "candidates_l4": {
            l3_code: get_l4_candidates(l3_code)
        },
        "meta": {
            "type": "single-label",
            "style": style_id,
            "target_l4": [l4_code],
        }
    }


def build_multi_appeal(l4_code_1: str, l4_code_2: str, style_id: str, idx: int) -> dict:
    l2_1, l3_1 = get_parents(l4_code_1)
    l2_2, l3_2 = get_parents(l4_code_2)

    l2_1_name = cats2_by_code.get(l2_1, "")
    l3_1_name = cats3_by_code.get(l3_1, "")
    l4_1_name = cats4_by_code.get(l4_code_1, "")

    l2_2_name = cats2_by_code.get(l2_2, "")
    l3_2_name = cats3_by_code.get(l3_2, "")
    l4_2_name = cats4_by_code.get(l4_code_2, "")

    style = STYLE_BY_ID[style_id]

    prompt = PROMPT_MULTI.format(
        l2_1_name=l2_1_name,
        l3_1_name=l3_1_name,
        l4_1_name=l4_1_name,
        l4_1_code=l4_code_1,
        l2_2_name=l2_2_name,
        l3_2_name=l3_2_name,
        l4_2_name=l4_2_name,
        l4_2_code=l4_code_2,
        style_instruction=style["instruction"]
    )

    summary = call_qwen(prompt)

    true_l2 = list(dict.fromkeys([f"{l2_1} {l2_1_name}", f"{l2_2} {l2_2_name}"]))
    true_l3 = list(dict.fromkeys([f"{l3_1} {l3_1_name}", f"{l3_2} {l3_2_name}"]))
    true_l4 = [f"{l4_code_1} {l4_1_name}", f"{l4_code_2} {l4_2_name}"]

    candidates_l3 = {}
    for l2_c in [l2_1, l2_2]:
        candidates_l3[l2_c] = get_l3_candidates(l2_c)

    candidates_l4 = {}
    for l3_c in [l3_1, l3_2]:
        candidates_l4[l3_c] = get_l4_candidates(l3_c)

    return {
        "file_name": f"synth_multi_{idx:04d}",
        "summary": summary,
        "true_l2": true_l2,
        "true_l3": true_l3,
        "true_l4": true_l4,
        "candidates_l3": candidates_l3,
        "candidates_l4": candidates_l4,
        "meta": {
            "type": "multi-label",
            "style": style_id,
            "target_l4": [l4_code_1, l4_code_2],
        }
    }


def plan_generation_tasks():
    """Builds list of all generation tasks (single and multi)."""
    analysis_path = RESULTS_DIR / "target_classes_for_synthesis.json"
    if not analysis_path.exists():
        raise FileNotFoundError(f"Missing {analysis_path}. Run analyze_dataset_distribution.py first.")

    with open(analysis_path, encoding="utf-8") as f:
        target_info = json.load(f)

    zero_classes = [c["code"] for c in target_info["zero_examples_l4"]]
    rare_classes_1 = [c["code"] for c in target_info["rare_examples_l4"] if c["count"] == 1]

    # Deterministic seed for reproducible task list
    rng = random.Random(42)

    tasks = []

    # 1. Single-label tasks for all 1,004 zero classes
    for i, code in enumerate(zero_classes, 1):
        style = rng.choices(STYLE_CHOICES, weights=STYLE_WEIGHTS)[0]
        tasks.append({
            "task_type": "single",
            "l4_code": code,
            "style": style,
            "idx": i,
        })

    # 2. Single-label tasks for 80 classes with only 1 example in dataset
    offset_single = len(zero_classes)
    for i, code in enumerate(rare_classes_1, offset_single + 1):
        style = rng.choices(STYLE_CHOICES, weights=STYLE_WEIGHTS)[0]
        tasks.append({
            "task_type": "single",
            "l4_code": code,
            "style": style,
            "idx": i,
        })

    # 3. Multi-label pairs: Pair zero classes logically
    # Group zero classes by L3 prefix
    l3_groups = {}
    for code in zero_classes:
        l3_prefix = ".".join(code.split(".")[:3])
        l3_groups.setdefault(l3_prefix, []).append(code)

    pairs = []
    unpaired = []

    for l3_prefix, group in l3_groups.items():
        rng.shuffle(group)
        for j in range(0, len(group) - 1, 2):
            pairs.append((group[j], group[j + 1]))
        if len(group) % 2 == 1:
            unpaired.append(group[-1])

    # For unpaired, pair within same L2
    l2_groups = {}
    for code in unpaired:
        l2_prefix = ".".join(code.split(".")[:2])
        l2_groups.setdefault(l2_prefix, []).append(code)

    unpaired_l2 = []
    for l2_prefix, group in l2_groups.items():
        rng.shuffle(group)
        for j in range(0, len(group) - 1, 2):
            pairs.append((group[j], group[j + 1]))
        if len(group) % 2 == 1:
            unpaired_l2.append(group[-1])

    # If any odd remain, pair them across domains
    rng.shuffle(unpaired_l2)
    for j in range(0, len(unpaired_l2) - 1, 2):
        pairs.append((unpaired_l2[j], unpaired_l2[j + 1]))

    # Add multi-label tasks
    for i, (c1, c2) in enumerate(pairs, 1):
        style = rng.choices(STYLE_CHOICES, weights=STYLE_WEIGHTS)[0]
        tasks.append({
            "task_type": "multi",
            "l4_1": c1,
            "l4_2": c2,
            "style": style,
            "idx": i,
        })

    return tasks


def main():
    print("=" * 75)
    print("ПОЛНОМАСШТАБНАЯ ГЕНЕРАЦИЯ СИНТЕТИЧЕСКОГО ДАТАСЕТА KERYX")
    print(f"Модель: {MODEL_NAME} (LM Studio)")
    print("=" * 75)

    all_tasks = plan_generation_tasks()
    total_tasks = len(all_tasks)
    print(f"Всего запланировано задач генерации: {total_tasks}")
    single_count = sum(1 for t in all_tasks if t["task_type"] == "single")
    multi_count = sum(1 for t in all_tasks if t["task_type"] == "multi")
    print(f"  - Однолейбловых (single-label): {single_count}")
    print(f"  - Мультилейбловых (multi-label): {multi_count} пар")

    # Load checkpoint if exists
    completed_records = []
    completed_keys = set()
    if CHECKPOINT_PATH.exists():
        try:
            with open(CHECKPOINT_PATH, encoding="utf-8") as f:
                completed_records = json.load(f)
            for r in completed_records:
                completed_keys.add(r["file_name"])
            print(f"Найден чекпоинт: уже готово {len(completed_records)} / {total_tasks} обращений.")
        except Exception as e:
            print(f"Предупреждение: ошибка чтения чекпоинта ({e}), начинаем заново.")

    start_idx = len(completed_records)
    t_start = time.perf_counter()
    save_interval = 25

    print("\nСтарт генерации обращений с чередованием стилей...\n")

    for i, task in enumerate(all_tasks, 1):
        # Determine expected file_name
        if task["task_type"] == "single":
            expected_fn = f"synth_single_{task['l4_code'].replace('.', '_')}_{task['idx']:04d}"
        else:
            expected_fn = f"synth_multi_{task['idx']:04d}"

        if expected_fn in completed_keys:
            continue

        t0 = time.perf_counter()
        if task["task_type"] == "single":
            rec = build_single_appeal(task["l4_code"], task["style"], task["idx"])
        else:
            rec = build_multi_appeal(task["l4_1"], task["l4_2"], task["style"], task["idx"])
        dt = time.perf_counter() - t0

        completed_records.append(rec)
        completed_keys.add(expected_fn)

        current_total = len(completed_records)
        elapsed = time.perf_counter() - t_start
        rate = (current_total - start_idx) / elapsed if elapsed > 0 else 0
        rem_tasks = total_tasks - current_total
        rem_time_min = (rem_tasks / rate / 60) if rate > 0 else 0

        # Periodic logging
        if current_total % 5 == 0 or current_total == total_tasks:
            print(
                f"[{current_total:4d}/{total_tasks}] "
                f"({current_total / total_tasks * 100:5.1f}%) | "
                f"Стиль: {STYLE_BY_ID[task['style']]['name'][:25]:<25} | "
                f"Время шага: {dt:4.2f}с | "
                f"Осталось: ~{rem_time_min:4.1f} мин"
            )

        # Periodic checkpoint
        if current_total % save_interval == 0 or current_total == total_tasks:
            with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
                json.dump(completed_records, f, ensure_ascii=False, indent=2)

    total_gen_time = time.perf_counter() - t_start
    print(f"\nСинтез завершен за {total_gen_time / 60:.2f} мин! Всего сгенерировано: {len(completed_records)} обращений.")

    # Save final synthetic file
    with open(FINAL_SYNTHETIC_PATH, "w", encoding="utf-8") as f:
        json.dump(completed_records, f, ensure_ascii=False, indent=2)
    print(f"Синтетический набор сохранен в: {FINAL_SYNTHETIC_PATH}")

    # Merge with original dataset
    print("\nОбъединение с оригинальным датасетом...")
    with open(ORIGINAL_DATASET_PATH, encoding="utf-8") as f:
        orig_dataset = json.load(f)

    # Clean meta from synthetic records for complete schema parity
    clean_synthetic = []
    for r in completed_records:
        clean_rec = {
            "file_name": r["file_name"],
            "summary": r["summary"],
            "true_l2": r["true_l2"],
            "true_l3": r["true_l3"],
            "true_l4": r["true_l4"],
            "candidates_l3": r["candidates_l3"],
            "candidates_l4": r["candidates_l4"],
        }
        clean_synthetic.append(clean_rec)

    augmented_dataset = orig_dataset + clean_synthetic
    with open(AUGMENTED_DATASET_PATH, "w", encoding="utf-8") as f:
        json.dump(augmented_dataset, f, ensure_ascii=False, indent=2)
    print(f"Итоговый датасет сохранен в: {AUGMENTED_DATASET_PATH}")
    print(f"  - Исходных обращений: {len(orig_dataset)}")
    print(f"  - Синтетических обращений: {len(clean_synthetic)}")
    print(f"  - Всего в dataset_augmented.json: {len(augmented_dataset)}")

    # Analysis of augmented coverage
    unique_l4_aug = set()
    for r in augmented_dataset:
        for t in r["true_l4"]:
            unique_l4_aug.add(t.split(" ")[0])

    print(f"\nПокрытие таксономии L4:")
    print(f"  - Было: 216 / 1220 ({216 / 1220 * 100:.1f}%)")
    print(f"  - Стало: {len(unique_l4_aug)} / 1220 ({len(unique_l4_aug) / 1220 * 100:.1f}%)")

    # Generate Markdown Report
    style_counts = {}
    for r in completed_records:
        s = r.get("meta", {}).get("style", "unknown")
        style_counts[s] = style_counts.get(s, 0) + 1

    report_lines = [
        "# Отчет о формировании аугментированного датасета KERYX",
        f"*Дата:* {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"*Генератор:* `{MODEL_NAME}` (LM Studio)",
        "",
        "## 1. Сводные метрики",
        f"- **Исходный датасет:** {len(orig_dataset)} обращений",
        f"- **Синтезировано обращений:** {len(clean_synthetic)} обращений",
        f"- **Итоговый аугментированный датасет:** **{len(augmented_dataset)}** обращений",
        f"- **Время генерации:** {total_gen_time / 60:.2f} мин (~{total_gen_time / len(clean_synthetic):.2f} с/обращение)",
        "",
        "## 2. Покрытие классификатора L4",
        f"- **Всего классов L4 в cats4.json:** 1 220",
        f"- **Покрытие до аугментации:** 216 классов (17.7%)",
        f"- **Покрытие после аугментации:** **{len(unique_l4_aug)} классов ({len(unique_l4_aug) / 1220 * 100:.1f}%)**",
        f"- **Zero-shot классов до:** 1 004",
        f"- **Zero-shot классов после:** **{1220 - len(unique_l4_aug)}**",
        "",
        "## 3. Распределение стилей синтетических обращений",
        "| Стиль | Количество | Доля |",
        "|---|---|---|",
    ]
    for s_id, count in sorted(style_counts.items(), key=lambda x: -x[1]):
        s_name = STYLE_BY_ID.get(s_id, {}).get("name", s_id)
        report_lines.append(f"| {s_name} | {count} | {count / len(clean_synthetic) * 100:.1f}% |")

    report_lines.extend([
        "",
        "## 4. Файлы датасетов",
        f"- Аугментированный датасет: [`dataset_augmented.json`](file:///{str(AUGMENTED_DATASET_PATH).replace(chr(92), '/')})",
        f"- Синтетические записи с метаданными: [`synthetic_appeals_full.json`](file:///{str(FINAL_SYNTHETIC_PATH).replace(chr(92), '/')})",
        "",
    ])

    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Отчет сохранен в: {REPORT_PATH}")
    print("=" * 75)


if __name__ == "__main__":
    main()
