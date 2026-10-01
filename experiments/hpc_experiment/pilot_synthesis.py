import json
import os
import random
import time
from pathlib import Path
import requests

# Paths
EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = EXPERIMENT_DIR / "results"
PILOT_OUTPUT_PATH = RESULTS_DIR / "pilot_synthetic_appeals.json"
PILOT_MD_PATH = RESULTS_DIR / "PILOT_SYNTHETIC_APPEALS.md"

LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL_NAME = "qwen/qwen3.5-9b"

# Load taxonomy
cats2 = json.load(open(DATA_DIR / "classifier" / "cats2.json", encoding="utf-8"))["categories"]
cats3 = json.load(open(DATA_DIR / "classifier" / "cats3.json", encoding="utf-8"))["categories"]
cats4 = json.load(open(DATA_DIR / "classifier" / "cats4.json", encoding="utf-8"))["categories"]

cats2_by_code = {c["code"]: c["name"] for c in cats2}
cats3_by_code = {c["code"]: c["name"] for c in cats3}
cats4_by_code = {c["code"]: c["name"] for c in cats4}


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


PROMPT_SINGLE = """Ты — сотрудник канцелярии органа исполнительной власти. Твоя задача — составить краткую суть (summary) обращения гражданина по заданной тематической статье классификатора обращений граждан Администрации Президента РФ.

Классификация обращения:
- Раздел (L2): {l2_name}
- Подтема (L3): {l3_name}
- Статья вопроса (L4): {l4_name} (код {l4_code})

ТРЕБОВАНИЯ К ТЕКСТУ СУТИ ОБРАЩЕНИЯ:
1. Объем: строго 2–3 предложения (35–55 слов) от третьего лица.
2. Стиль: официальная выжимка канцелярии (например: "Гражданин обратился в ... с жалобой на ...", "Индивидуальный предприниматель просит ...", "Пенсионерка направила обращение ...").
3. Содержание: смоделируй правдоподобную жизненную ситуацию гражданина в российском городе (например, Челябинск или область), которая ТОЧНО и ОДНОЗНАЧНО относится к указанной статье L4. Укажи конкретные реалистичные детали (наименование органа, организации, суть проблемы) и конкретное требование заявителя.
4. ФОРМАТ ВЫВОДА: Верни ТОЛЬКО текст сути обращения. Никаких кавычек, предисловий, пояснений и списков.
"""

PROMPT_MULTI = """Ты — сотрудник канцелярии органа исполнительной власти. Твоя задача — составить краткую суть (summary) комплексного обращения гражданина, в котором ОДНОВРЕМЕННО затрагиваются ДВЕ проблемы из классификатора обращений граждан Администрации Президента РФ.

Первая проблема (L4): {l4_1_name} (Раздел: {l2_1_name} → {l3_1_name})
Вторая проблема (L4): {l4_2_name} (Раздел: {l2_2_name} → {l3_2_name})

ТРЕБОВАНИЯ К ТЕКСТУ СУТИ ОБРАЩЕНИЯ:
1. Объем: строго 2–4 предложения (40–65 слов) от третьего лица.
2. Стиль: официальная выжимка канцелярии.
3. Содержание: смоделируй единую реалистичную жизненную ситуацию гражданина, где обе проблемы логически переплетены (например, первая проблема повлекла за собой вторую, либо гражданин в одном обращении выдвигает требования по обоим взаимосвязанным пунктам). Обе тематики должны быть чётко и явно отражены в описании ситуации.
4. ФОРМАТ ВЫВОДА: Верни ТОЛЬКО текст сути обращения. Никаких кавычек, предисловий, пояснений и мета-комментариев.
"""


def call_qwen(prompt: str) -> str:
    # Use assistant prefill to instantly bypass thinking and get clean summary
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "</think>\n"}
        ],
        "temperature": 0.4,
        "max_tokens": 300,
        "stream": False,
    }
    resp = requests.post(LM_STUDIO_URL, json=payload, timeout=60)
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"].strip()
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1].strip()
    return text


def build_single_record(l4_code: str, idx: int) -> dict:
    l2_code, l3_code = get_parents(l4_code)
    l2_name = cats2_by_code.get(l2_code, "")
    l3_name = cats3_by_code.get(l3_code, "")
    l4_name = cats4_by_code.get(l4_code, "")

    prompt = PROMPT_SINGLE.format(
        l2_name=l2_name,
        l3_name=l3_name,
        l4_name=l4_name,
        l4_code=l4_code,
    )

    summary = call_qwen(prompt)

    return {
        "file_name": f"synth_single_{l4_code.replace('.', '_')}_{idx:03d}.pdf",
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
            "target_l4": l4_code,
        }
    }


def build_multi_record(l4_code_1: str, l4_code_2: str, idx: int) -> dict:
    l2_1, l3_1 = get_parents(l4_code_1)
    l2_2, l3_2 = get_parents(l4_code_2)

    l2_1_name = cats2_by_code.get(l2_1, "")
    l3_1_name = cats3_by_code.get(l3_1, "")
    l4_1_name = cats4_by_code.get(l4_code_1, "")

    l2_2_name = cats2_by_code.get(l2_2, "")
    l3_2_name = cats3_by_code.get(l3_2, "")
    l4_2_name = cats4_by_code.get(l4_code_2, "")

    prompt = PROMPT_MULTI.format(
        l2_1_name=l2_1_name,
        l3_1_name=l3_1_name,
        l4_1_name=l4_1_name,
        l2_2_name=l2_2_name,
        l3_2_name=l3_2_name,
        l4_2_name=l4_2_name,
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
        "file_name": f"synth_multi_{idx:03d}.pdf",
        "summary": summary,
        "true_l2": true_l2,
        "true_l3": true_l3,
        "true_l4": true_l4,
        "candidates_l3": candidates_l3,
        "candidates_l4": candidates_l4,
        "meta": {
            "type": "multi-label",
            "target_l4": [l4_code_1, l4_code_2],
        }
    }


# Selected target categories from completely zero-shot / rare domains
SINGLE_TARGETS = [
    # Финансы (сейчас 0 примеров в датасете)
    "0003.0008.0086.0537",  # Государственная политика в налоговой сфере
    "0003.0008.0086.0538",  # Налог на доходы физических лиц
    # Правосудие / Приставы (сейчас 0 примеров)
    "0004.0019.0179.1104",  # Деятельность судебных приставов
    # Труд и занятость
    "0002.0006.0065.0261",  # Увольнение и восстановление на работе
    # Здравоохранение
    "0002.0014.0143.0419",  # Обращение и производство лекарственных средств
    # Охрана природы / экология
    "0003.0011.0122.0834",  # Загрязнение окружающей среды, сбросы, выбросы, отходы
    # Семья / дети
    "0002.0004.0049.0237",  # Защита прав детей (в том числе сирот)
]

MULTI_TARGETS = [
    # 1. Intra-L3 (внутри земельного контроля): самозахват земли + нецелевое использование
    ("0003.0011.0123.0843", "0003.0011.0123.0844"),
    # 2. Cross-domain: Задержка зарплаты (Труд) + Жалоба на бездействие трудовой инспекции (Органы юстиции)
    ("0002.0006.0065.0261", "0004.0019.0179.1102"),
    # 3. Cross-domain: Отказ в льготных лекарствах (Здравоохранение) + Невыплата пособия (Соцзащита)
    ("0002.0014.0143.0419", "0002.0007.0072.0288"),
    # 4. Cross-domain: Загрязнение воздуха выбросами (Экология) + Просьба о проверке предприятия (Правопорядок)
    ("0003.0011.0122.0834", "0004.0016.0162.1002"),
]


def main():
    print("=" * 70)
    print("ПИЛОТНАЯ ГЕНЕРАЦИЯ СИНТЕТИЧЕСКОГО ДАТАСЕТА (Qwen 3.5 9B)")
    print("=" * 70)

    generated_records = []
    t_start = time.perf_counter()

    print("\n>>> ГЕНЕРАЦИЯ SINGLE-LABEL ОБРАЩЕНИЙ (7 примеров)...")
    for i, code in enumerate(SINGLE_TARGETS, 1):
        name = cats4_by_code.get(code, "Unknown")
        print(f"[{i}/7] Синтез под L4 {code}: {name[:45]}...")
        t0 = time.perf_counter()
        rec = build_single_record(code, i)
        dt = time.perf_counter() - t0
        print(f"     Успешно за {dt:.2f} сек.")
        print(f"     Summary: {rec['summary']}\n")
        generated_records.append(rec)

    print("\n>>> ГЕНЕРАЦИЯ MULTI-LABEL ОБРАЩЕНИЙ (4 парных примера)...")
    for i, (c1, c2) in enumerate(MULTI_TARGETS, 1):
        n1 = cats4_by_code.get(c1, "Unknown")
        n2 = cats4_by_code.get(c2, "Unknown")
        print(f"[{i}/4] Синтез мультилейбл: {n1[:30]} + {n2[:30]}...")
        t0 = time.perf_counter()
        rec = build_multi_record(c1, c2, i)
        dt = time.perf_counter() - t0
        print(f"     Успешно за {dt:.2f} сек.")
        print(f"     Summary: {rec['summary']}\n")
        generated_records.append(rec)

    total_time = time.perf_counter() - t_start

    # Save JSON
    with open(PILOT_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(generated_records, f, ensure_ascii=False, indent=2)

    # Save readable Markdown
    md_lines = [
        "# Отчет о пилотной генерации синтетических данных",
        f"*Всего сгенерировано:* {len(generated_records)} обращений",
        f"*Время генерации:* {total_time:.2f} сек ({total_time/len(generated_records):.2f} с/обращение)",
        f"*Модель:* `{MODEL_NAME}` (LM Studio)",
        "",
        "---",
        "",
    ]

    for i, r in enumerate(generated_records, 1):
        m = r["meta"]
        md_lines.append(f"### Пример {i} ({m['type'].upper()})")
        md_lines.append(f"**ID файла:** `{r['file_name']}`  ")
        md_lines.append(f"**True L2:** {', '.join(r['true_l2'])}  ")
        md_lines.append(f"**True L3:** {', '.join(r['true_l3'])}  ")
        md_lines.append(f"**True L4:** {', '.join(r['true_l4'])}  ")
        md_lines.append(f"\n> **Суть обращения (Summary):**\n> {r['summary']}\n")
        md_lines.append(f"*Кандидаты L4 (варианты для NLI):* {sum(len(v) for v in r['candidates_l4'].values())} шт.")
        md_lines.append("\n---\n")

    PILOT_MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")

    print("=" * 70)
    print(f"Пилотная генерация завершена за {total_time:.2f} сек!")
    print(f"JSON сохранен в: {PILOT_OUTPUT_PATH}")
    print(f"MD отчет сохранен в: {PILOT_MD_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
