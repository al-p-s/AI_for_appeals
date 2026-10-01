"""HPC Experiment: Training KERYX on Augmented Dataset (Sequential L2 -> L3 -> L4)

- Dataset: data/sets_to_learn/dataset_augmented.json (2,930 appeals, 100% L4 taxonomy coverage)
- Checkpoints: experiments/hpc_experiment/models/augmented/{L2, L3, L4}
- Results: experiments/hpc_experiment/results/augmented/
- Metrics & Comparison: generates AUGMENTED_VS_BASELINE_REPORT.md comparing against baseline_summary.json
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# Paths
EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = EXPERIMENT_DIR / "logs" / "augmented"
RESULTS_DIR = EXPERIMENT_DIR / "results" / "augmented"
MODELS_DIR = EXPERIMENT_DIR / "models" / "augmented"
BASELINE_SUMMARY = EXPERIMENT_DIR / "results" / "baseline_summary.json"
COMPARISON_REPORT = EXPERIMENT_DIR / "results" / "AUGMENTED_VS_BASELINE_REPORT.md"

DATASET_PATH = DATA_DIR / "sets_to_learn" / "dataset_augmented.json"
TRAIN_SCRIPT = PROJECT_ROOT / "src" / "fine-tuning" / "train_keryx_multi.py"
PYTHON_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

LOGS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def get_gpu_info():
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            total_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
            allocated_mem = torch.cuda.memory_allocated(0) / (1024 ** 2)
            return {
                "available": True,
                "name": device_name,
                "total_vram_mb": round(total_mem, 1),
                "allocated_vram_mb": round(allocated_mem, 1),
            }
    except Exception as e:
        return {"available": False, "error": str(e)}
    return {"available": False}


def assess_vram():
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,nounits,noheader"],
            capture_output=True, text=True, check=True
        )
        used_mb, free_mb = [float(x.strip()) for x in res.stdout.strip().split(",")]
        return used_mb, free_mb
    except Exception:
        return 0.0, 16000.0


def run_level(level: int):
    log_file = LOGS_DIR / f"train_L{level}_aug.log"
    print("\n" + "=" * 70, flush=True)
    print(f">>> [СТАРТ] Обучение модели уровня L{level} на расширенном датасете", flush=True)
    print(f"    Лог: {log_file}", flush=True)
    print(f"    Выходной каталог модели: {MODELS_DIR / f'L{level}'}", flush=True)
    print("=" * 70, flush=True)

    cmd = [
        str(PYTHON_EXE),
        "-u",
        str(TRAIN_SCRIPT),
        "--level", str(level),
        "--dataset_path", str(DATASET_PATH),
        "--output_dir", str(MODELS_DIR),
        "--results_dir", str(RESULTS_DIR),
    ]

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    t0 = time.perf_counter()
    with open(log_file, "w", encoding="utf-8", errors="replace") as f_log:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=str(PROJECT_ROOT),
        )

        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            f_log.write(line)
            f_log.flush()

        proc.wait()

    duration = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Обучение уровня L{level} завершилось с ошибкой (код {proc.returncode})")

    print(f"\n>>> [УСПЕХ] Уровень L{level} завершен за {duration:.2f} сек ({duration/60:.2f} мин)", flush=True)
    return duration


def generate_comparison_report(augmented_summary: dict):
    if not BASELINE_SUMMARY.exists():
        print(f"[-] Файл базовой оценки {BASELINE_SUMMARY} не найден, сравнительный отчет пропущен.")
        return

    with open(BASELINE_SUMMARY, encoding="utf-8") as f:
        base = json.load(f)

    aug = augmented_summary

    lines = [
        "# Сравнительный отчет: Baseline vs Augmented KERYX",
        f"*Дата эксперимента:* {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"*Оборудование:* {aug['hardware']['gpu']} ({aug['hardware']['total_vram_mb']} МБ VRAM)",
        "",
        "## 1. Сравнение параметров датасетов",
        "| Параметр | Baseline (Исходный) | Augmented (Расширенный) | Изменение |",
        "|---|---|---|---|",
        "| Всего примеров | 1 340 | **2 930** | **+1 590 (+118.7%)** |",
        "| Покрытие L4 (cats4.json) | 216 / 1220 (17.7%) | **1 220 / 1 220 (100.0%)** | **+1 004 класса (100% таксономии)** |",
        "| Zero-shot классов L4 | 1 004 (82.3%) | **0 (0.0%)** | **Ликвидированы (-100%)** |",
        "",
        "## 2. Сравнение качества классификации (Validation Set)",
        "| Уровень | Метрика | Baseline | Augmented | Дельта (Δ) |",
        "|---|---|---|---|---|",
    ]

    for lvl in [2, 3, 4]:
        b_sum = base.get("levels_summary", {}).get(f"L{lvl}", {})
        a_sum = aug.get("levels_summary", {}).get(f"L{lvl}", {})

        b_best = b_sum.get("best_val_score", 0.0)
        a_best = a_sum.get("best_val_score", 0.0)
        delta_score = a_best - b_best

        b_metrics = b_sum.get("final_val_metrics", {})
        a_metrics = a_sum.get("final_val_metrics", {})

        b_exact = b_metrics.get("exact", 0.0)
        a_exact = a_metrics.get("exact", 0.0)
        delta_exact = a_exact - b_exact

        b_jaccard = b_metrics.get("jaccard", 0.0)
        a_jaccard = a_metrics.get("jaccard", 0.0)
        delta_jaccard = a_jaccard - b_jaccard

        b_partial = b_metrics.get("partial", 0.0)
        a_partial = a_metrics.get("partial", 0.0)
        delta_partial = a_partial - b_partial

        lines.append(f"| **L{lvl}** | Cls Accuracy (Best) | {b_best*100:.2f}% | **{a_best*100:.2f}%** | {delta_score*100:+.2f}% |")
        lines.append(f"| **L{lvl}** | Exact Match (Final) | {b_exact*100:.2f}% | **{a_exact*100:.2f}%** | {delta_exact*100:+.2f}% |")
        lines.append(f"| **L{lvl}** | Jaccard Similarity   | {b_jaccard*100:.2f}% | **{a_jaccard*100:.2f}%** | {delta_jaccard*100:+.2f}% |")
        lines.append(f"| **L{lvl}** | Partial Hit Rate     | {b_partial*100:.2f}% | **{a_partial*100:.2f}%** | {delta_partial*100:+.2f}% |")

    lines.extend([
        "",
        "## 3. Сравнение времени обучения и утилизации ресурсов",
        "| Уровень | Время Baseline | Время Augmented | Затраты VRAM (Peak) |",
        "|---|---|---|---|",
    ])

    for lvl in [2, 3, 4]:
        t_b = base.get("timings_seconds", {}).get(f"t_L{lvl}", 0.0)
        t_a = aug.get("timings_seconds", {}).get(f"t_L{lvl}", 0.0)
        vram_a = aug.get("levels_summary", {}).get(f"L{lvl}", {}).get("peak_vram_mb", 0.0)
        lines.append(f"| **L{lvl}** | {t_b:.1f}с ({t_b/60:.1f}м) | **{t_a:.1f}с ({t_a/60:.1f}м)** | {vram_a:.1f} МБ |")

    t_b_total = base.get("timings_seconds", {}).get("T_seq", 0.0)
    t_a_total = aug.get("timings_seconds", {}).get("T_seq", 0.0)
    lines.extend([
        f"| **Всего (T_seq)** | {t_b_total:.1f}с ({t_b_total/60:.1f}м) | **{t_a_total:.1f}с ({t_a_total/60:.1f}м)** | — |",
        "",
        "## 4. Контрольные точки (Checkpoints)",
        f"- Модель L2: [`experiments/hpc_experiment/models/augmented/L2`](file:///{str(MODELS_DIR / 'L2').replace(chr(92), '/')})",
        f"- Модель L3: [`experiments/hpc_experiment/models/augmented/L3`](file:///{str(MODELS_DIR / 'L3').replace(chr(92), '/')})",
        f"- Модель L4: [`experiments/hpc_experiment/models/augmented/L4`](file:///{str(MODELS_DIR / 'L4').replace(chr(92), '/')})",
        "",
    ])

    COMPARISON_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[+] Сравнительный отчет сформирован: {COMPARISON_REPORT}")


def main():
    start_all = time.perf_counter()
    gpu_info = get_gpu_info()
    used_mb, free_mb = assess_vram()

    print("=" * 70, flush=True)
    print("HPC EXPERIMENT: ОБУЧЕНИЕ KERYX НА РАСШИРЕННОМ ДАТАСЕТЕ", flush=True)
    print(f"Датасет: {DATASET_PATH}", flush=True)
    print(f"GPU: {gpu_info.get('name')}", flush=True)
    print(f"Свободно VRAM: {free_mb:.1f} МБ (~{free_mb/1024:.2f} ГБ)", flush=True)
    print("=" * 70, flush=True)

    if free_mb < 5000:
        print(f"[-] Внимание: доступно только {free_mb/1024:.2f} ГБ VRAM. Рекомендуется закрыть сторонние процессы GPU.")

    timings = {}
    metrics = {}

    for lvl in [2, 3, 4]:
        t_lvl = run_level(lvl)
        timings[f"L{lvl}"] = round(t_lvl, 2)

        m_file = RESULTS_DIR / f"metrics_L{lvl}.json"
        if m_file.exists():
            with open(m_file, encoding="utf-8") as f:
                metrics[f"L{lvl}"] = json.load(f)

    total_seq_time = sum(timings.values())
    total_wall_time = time.perf_counter() - start_all

    summary = {
        "timestamp": datetime.now().isoformat(),
        "dataset_path": str(DATASET_PATH),
        "hardware": {
            "gpu": gpu_info.get("name", "Unknown"),
            "total_vram_mb": gpu_info.get("total_vram_mb"),
            "initial_free_vram_mb": free_mb,
        },
        "timings_seconds": {
            "t_L2": timings.get("L2"),
            "t_L3": timings.get("L3"),
            "t_L4": timings.get("L4"),
            "T_seq": round(total_seq_time, 2),
            "T_wall_total": round(total_wall_time, 2),
        },
        "levels_summary": {
            f"L{lvl}": {
                "duration_seconds": timings.get(f"L{lvl}"),
                "peak_vram_mb": metrics.get(f"L{lvl}", {}).get("peak_vram_mb"),
                "best_val_score": metrics.get(f"L{lvl}", {}).get("best_val_score"),
                "final_val_metrics": (
                    metrics.get(f"L{lvl}", {}).get("history", [{}])[-1].get("val_metrics")
                    if metrics.get(f"L{lvl}", {}).get("history") else {}
                ),
            }
            for lvl in [2, 3, 4]
        },
    }

    summary_file = RESULTS_DIR / "augmented_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70, flush=True)
    print("ИТОГИ ОБУЧЕНИЯ НА РАСШИРЕННОМ ДАТАСЕТЕ", flush=True)
    print("=" * 70, flush=True)
    print(f"Время L2:   {timings.get('L2'):.2f} с ({timings.get('L2')/60:.2f} мин)", flush=True)
    print(f"Время L3:   {timings.get('L3'):.2f} с ({timings.get('L3')/60:.2f} мин)", flush=True)
    print(f"Время L4:   {timings.get('L4'):.2f} с ({timings.get('L4')/60:.2f} мин)", flush=True)
    print(f"Суммарное T_seq = {total_seq_time:.2f} с ({total_seq_time/60:.2f} мин)", flush=True)
    print(f"Итоговый JSON: {summary_file}", flush=True)

    # Generate comparison report
    generate_comparison_report(summary)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
