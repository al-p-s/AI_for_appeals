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
LOGS_DIR = EXPERIMENT_DIR / "logs"
RESULTS_DIR = EXPERIMENT_DIR / "results"
MODELS_DIR = EXPERIMENT_DIR / "models" / "baseline"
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
            reserved_mem = torch.cuda.memory_reserved(0) / (1024 ** 2)
            return {
                "available": True,
                "name": device_name,
                "total_vram_mb": round(total_mem, 1),
                "allocated_vram_mb": round(allocated_mem, 1),
                "reserved_vram_mb": round(reserved_mem, 1),
            }
    except Exception as e:
        return {"available": False, "error": str(e)}
    return {"available": False}


def assess_hardware(gpu_info):
    print("=" * 70)
    print("HPC EXPERIMENT: ОЦЕНКА ЖЕЛЕЗА И ПАРАЛЛЕЛИЗМА")
    print("=" * 70)

    if not gpu_info.get("available"):
        print("[-] CUDA GPU не обнаружена. Обучение возможно только на CPU (очень медленно).")
        return {"can_sequential": False, "can_parallel": False}

    print(f"[+] GPU: {gpu_info['name']}")
    print(f"[+] Всего VRAM: {gpu_info['total_vram_mb']} МБ (~{gpu_info['total_vram_mb']/1024:.1f} ГБ)")

    # Проверка через nvidia-smi для точного свободного места с учетом сторонних процессов (LM Studio)
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,nounits,noheader"],
            capture_output=True, text=True, check=True
        )
        used_mb, free_mb = [float(x.strip()) for x in res.stdout.strip().split(",")]
        print(f"[+] Занято в VRAM (всеми процессами ОС): {used_mb:.1f} МБ")
        print(f"[+] Свободно в VRAM: {free_mb:.1f} МБ (~{free_mb/1024:.2f} ГБ)")
    except Exception:
        used_mb = 0
        free_mb = gpu_info["total_vram_mb"]

    # Оценка затрат VRAM на 1 процесс KERYX (batch_size=16, seq_len=256, AdamW FP32)
    # USER2-base (150M) + AdamW (1.2GB) + activations + CUDA context ~ 3.8-4.2 GB
    EST_PROCESS_VRAM = 4200.0  # МБ
    PARALLEL_PROCESSES = 3
    TOTAL_PARALLEL_NEEDED = EST_PROCESS_VRAM * PARALLEL_PROCESSES  # ~12.6 ГБ

    can_seq = free_mb >= EST_PROCESS_VRAM
    can_par = free_mb >= TOTAL_PARALLEL_NEEDED

    print("-" * 70)
    print(f"Требуется на 1 процесс обучения (L2/L3/L4): ~{EST_PROCESS_VRAM/1024:.1f} ГБ VRAM")
    print(f"Требуется на 3 одновременных процесса:      ~{TOTAL_PARALLEL_NEEDED/1024:.1f} ГБ VRAM")
    print("-" * 70)

    if can_seq:
        print("[+] Последовательный запуск (Sequential L2 -> L3 -> L4): ВОЗМОЖЕН")
    else:
        print(f"[-] Последовательный запуск: РИСК OOM (свободно {free_mb/1024:.1f} ГБ < {EST_PROCESS_VRAM/1024:.1f} ГБ)")

    if can_par:
        print("[+] Параллельный запуск (Parallel L2 || L3 || L4): ВОЗМОЖЕН на этой GPU")
    else:
        print(f"[-] Параллельный запуск на текущей рабочей станции: НЕ РЕКОМЕНДУЕТСЯ (РИСК CUDA OOM)")
        print(f"    Причина: свободно {free_mb/1024:.1f} ГБ VRAM (часть занята фоновыми сервисами LM Studio).")
        print(f"    Для параллельного обучения 3 моделей требуется >= 13-14 ГБ чистой VRAM либо несколько GPU,")
        print(f"    что как раз является предметом целевого исследования на суперкомпьютерном кластере.")

    print("=" * 70)
    return {
        "can_sequential": can_seq,
        "can_parallel": can_par,
        "free_vram_mb": free_mb,
        "used_vram_mb": used_mb,
    }


def run_level_sequential(level: int):
    log_file = LOGS_DIR / f"train_L{level}_seq.log"
    print(f"\n>>> [СТАРТ] Запуск обучения уровня L{level} (лог: {log_file.name})")

    cmd = [
        str(PYTHON_EXE),
        "-u",
        str(TRAIN_SCRIPT),
        "--level", str(level),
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

    print(f">>> [УСПЕХ] Уровень L{level} завершен за {duration:.2f} сек ({duration/60:.2f} мин)")
    return duration


def main():
    start_all = time.perf_counter()
    gpu_info = get_gpu_info()
    assessment = assess_hardware(gpu_info)

    if not assessment["can_sequential"]:
        print("[!] Недостаточно VRAM даже для последовательного запуска. Завершение.")
        sys.exit(1)

    print("\nНачинаем Этап 1.1: Последовательные замеры базовой производительности (Baseline)...")

    timings = {}
    metrics = {}

    for lvl in [2, 3, 4]:
        t_lvl = run_level_sequential(lvl)
        timings[f"L{lvl}"] = round(t_lvl, 2)

        # Читаем сохраненные метрики
        m_file = RESULTS_DIR / f"metrics_L{lvl}.json"
        if m_file.exists():
            with open(m_file, encoding="utf-8") as f:
                metrics[f"L{lvl}"] = json.load(f)

    total_seq_time = sum(timings.values())
    total_wall_time = time.perf_counter() - start_all

    # Формируем итоговое саммари эксперимента
    summary = {
        "timestamp": datetime.now().isoformat(),
        "hardware": {
            "gpu": gpu_info.get("name", "Unknown"),
            "total_vram_mb": gpu_info.get("total_vram_mb"),
            "initial_free_vram_mb": assessment.get("free_vram_mb"),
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
        "parallel_feasibility_notes": (
            "На локальном стенде (1x GPU RTX 5070 Ti 16GB) одновременный запуск 3 процессов "
            "требует суммарно ~12.5-13.5 ГБ VRAM. С учетом фоновых процессов инференса "
            "LM Studio (~10.5 ГБ) параллельный запуск на одном GPU вызовет CUDA OOM. "
            "Параллельный запуск (Test 1.2) целесообразно проводить на вычислительных узлах "
            "суперкомпьютера / multi-GPU конфигурации с разделением по CUDA_VISIBLE_DEVICES."
        ),
    }

    summary_file = RESULTS_DIR / "baseline_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("ИТОГИ ЭТАПА 1.1 (БАЗОВЫЕ ПОСЛЕДОВАТЕЛЬНЫЕ ЗАМЕРЫ T_seq)")
    print("=" * 70)
    print(f"Время L2:   {timings.get('L2'):.2f} с ({timings.get('L2')/60:.2f} мин)")
    print(f"Время L3:   {timings.get('L3'):.2f} с ({timings.get('L3')/60:.2f} мин)")
    print(f"Время L4:   {timings.get('L4'):.2f} с ({timings.get('L4')/60:.2f} мин)")
    print(f"Суммарное T_seq = {total_seq_time:.2f} с ({total_seq_time/60:.2f} мин)")
    print(f"Полное астрономическое время: {total_wall_time:.2f} с ({total_wall_time/60:.2f} мин)")
    print(f"Файл сводного отчета сохранен в: {summary_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()

