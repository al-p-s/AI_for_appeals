# AI for Appeals

Система автоматической обработки, распознавания и классификации входящих обращений граждан в администрацию города по **Тематическому классификатору Администрации Президента РФ** (4-уровневая иерархия кодов формата `xxxx.xxxx.xxxx.xxxx`).

Пайплайн принимает скан или PDF-документ (`PDF`, `JPG`, `PNG`, `BMP`, `TIFF`, `WEBP`), распознаёт текст, формирует краткую суть обращения, выполняет каскадную многоуровневую классификацию (`L2 -> L3 -> L4`), определяет 8 служебных реквизитов, извлекает сущности (NER) и формирует валидный **UTF-16 XML** для импорта в муниципальную СЭД с привязкой к ведомственным справочникам (`RowID`).

> Подробная документация:
> - [docs/T_DECISION_VS_KERYX_SUMMARY.md](docs/T_DECISION_VS_KERYX_SUMMARY.md) - сравнительная справка по итоговому решению (`T-Decision-1-4B` Multi-Adapter vs `KERYX`)
> - [docs/PROJECT_EVOLUTION_AND_HISTORY.md](docs/PROJECT_EVOLUTION_AND_HISTORY.md) - история экспериментов, метрики и эволюция архитектуры
> - [docs/ACTION_PLAN.md](docs/ACTION_PLAN.md) - план ближайших экспериментов и доработок
> - [docs/SERVER_REQS_AND_SPEC.txt](docs/SERVER_REQS_AND_SPEC.txt) - спецификация моделей и требования к серверу

---

## Архитектура и интеграция с СЭД

Архитектура разделена на три слоя: **входящие сервисы** (`services`), **ядро обработки** (`pipeline` + `loaders`) и **исходящие интеграции** (`integrations`). Основной сценарий внедрения - асинхронный поток через горячую папку: сканы поступают в `input/`, обрабатываются в очереди без ожидания в UI оператора, и в СЭД создаётся черновик карточки (через XML-выгрузку или клиент API СЭД).

![Архитектура пайплайна AI for Appeals](assets/pipeline_architecture.svg)

---

## Актуальные модели и стек

| Этап | Модель / движок | Где запускается / хранится | Назначение |
|---|---|---|---|
| **OCR (основной)** | `glm-ocr` (VLM) | LM Studio (`LMSTUDIO_OCR_MODEL`) | Распознавание сканов и PDF с сохранением структуры, таблиц и шапок в Markdown |
| **OCR (резервный)** | `PaddleOCR` + `EasyOCR` | Локально (`ocr_paddle.py`) | Автоматический fallback при сбое GLM-OCR + извлечение текстового слоя PDF |
| **OCR (эксперимент, CPU)** | `ocria-nano-1` (`LiteParse`) | `models/ocria-nano/` | Лёгкий локальный ONNX-движок без VRAM для проверки на чистых документах (`run_ocria_ocr.py`) |
| **Суммаризация и NER** | `qwen3.8-9b-distill` | LM Studio (`LMSTUDIO_CHAT_MODEL`) | Выделение сути обращения для XML (`reasoning_effort="none"`) и 3-этапный NER (персональные данные, адрес, организация-отправитель) |
| **Классификация L2–L4** *(основная)* | **`T-Decision-1-4B` Multi-Adapter** *(T-Tech, Apache 2.0)* | `models/T-Decision-1-4B/`<br/>+ адаптер `T-Decision-1-4B-qlora-rawmix/` | Каскадная multi-label классификация по классификатору АП РФ напрямую по сырому тексту (до 4 096 токенов, 4-bit NF4, порог `rel_0.8`) |
| **Реквизиты карточки (8 полей)** *(основная)* | **`T-Decision-1-4B` (адаптер `fields`)** | `models/T-Decision-1-4B-qlora-fields/` | Переключаемый `<1 мс` LoRA-адаптер поверх той же базовой модели: `AppealKind`, `ConsiderationType`, `DeliveryTypeId`, `ItemID`, `PetitionerCategory`, `PetitionerDistrict`, `RegistrationPlaceId`, `StatusId` |
| **Классификатор (fallback)** | **KERYX** + **KERYXes_for_fields** (`USER2-base`) | `models/KERYX_2930_aug/`<br/>`models/KERYX_1340_G/`<br/>`models/KERYXes_for_fields/` | Резервный ансамбль из 11 Cross-Encoder моделей (`fp16`), активируется через `CLASSIFIER_BACKEND=keryx` |
| **Сервисный слой** | Watchdog + `queue.Queue`, FastAPI, Gradio | `src/appeal_processor/services/` | Горячая папка, REST API, веб-демо |

---

## Структура проекта

```text
AI_for_appeals/
├── .env.example                       # Шаблон переменных окружения
├── .gitignore
├── requirements.txt                   # Зависимости Python
├── README.md
│
├── assets/
│   └── pipeline_architecture.svg      # Векторная схема архитектуры пайплайна
│
├── docs/                              # Документация проекта и спецификации
│   ├── ACTION_PLAN.md
│   ├── PROJECT_EVOLUTION_AND_HISTORY.md
│   ├── SERVER_REQS_AND_SPEC.txt
│   └── T_DECISION_VS_KERYX_SUMMARY.md # Итоговая сравнительная справка (T-Decision vs KERYX)
│
├── data/
│   ├── classifier/                    # Справочники АП РФ (cats1-4.json), category_fields.json, XML СЭД (all_refs, orgs)
│   ├── samples/                       # Тестовые PDF-примеры (268-5.pdf, 337-9-1.pdf)
│   └── sets_to_learn/                 # Обучающие, аугментированные и тестовые датасеты (1340_G, 2930_aug, fields, 100_test)
│
├── models/                            # Чекпоинты T-Decision-1-4B + LoRA-адаптеры, резервные KERYX/USER2-base, ocria-nano (вне git)
│
├── src/
│   ├── appeal_processor/              # Основной сервис и ядро пайплайна
│   │   ├── config.py                  # Централизованная конфигурация путей, T-Decision и LM Studio
│   │   ├── logging_config.py          # Настройка логирования
│   │   ├── loaders/                   # tdecision_loader (4-bit Multi-Adapter), qwen_loader, keryx_loader (fallback)
│   │   ├── pipeline/                  # core (AppealResult), ocr_glm, ocr_paddle, summarizer, classifier, field_classifier, ner
│   │   ├── integrations/              # xml_export (экспорт UTF-16 XML для СЭД; задел под API СЭД)
│   │   └── services/                  # watcher.py, api.py, gradio_app.py
│   │
│   └── fine-tuning/                   # Скрипты дообучения QLoRA (train_t_decision_qlora.py) и KERYX (train_keryx_multi.py, train_keryx_field.py)
│
└── scripts/                           # Единичные CLI-прогоны и офлайн-подготовка данных
    ├── run_single.py                  # Одиночный прогон документа -> XML
    ├── run_batch.py                   # Пакетный бенчмарк на 100 контрольных обращениях
    ├── run_ocria_ocr.py               # Тест CPU OCR (ocria-nano-1 / LiteParse)
    ├── data_prep/                     # Сборка и выверка датасетов (build_hier_dataset, create_fields_dataset и др.)
    └── augmentation/                  # Анализ дисбаланса и генерация синтетики (analyze_dataset_distribution, generate_augmented_dataset)
```

---

## Быстрый старт

### 1. Настройка окружения
Установите зависимости и скопируйте шаблон конфигурации:
```bash
pip install -r requirements.txt
cp .env.example .env
```
Основные переменные `.env`:
- `CLASSIFIER_BACKEND` - активный классификатор: `tdecision` *(по умолчанию)* или `keryx` *(резервный откат)*.
- `TDECISION_MODEL_DIR`, `TDECISION_HIERARCHY_ADAPTER_DIR`, `TDECISION_FIELDS_ADAPTER_DIR` - пути к базовой `T-Decision-1-4B` и LoRA-адаптерам (`qlora-rawmix` + `qlora-fields`).
- `TDECISION_LOAD_IN_4BIT` - загрузка в 4-bit NF4 (`true` по умолчанию, `~4.5 ГБ` VRAM) или `bf16` (`false`).
- `TDECISION_REL_THRESHOLD_L2/L3/L4` - относительный порог мультилейбл-отбора (`0.8` по умолчанию).
- `KERYX_BASE_DIR` - поколение резервного классификатора KERYX (`models/KERYX_2930_aug`).
- `HOT_DIR`, `INPUT_DIR`, `OUTPUT_DIR`, `PROCESSED_DIR`, `ERRORS_DIR` - контур горячей папки `watcher`.
- `LMSTUDIO_BASE_URL`, `LMSTUDIO_OCR_MODEL`, `LMSTUDIO_CHAT_MODEL` - подключение к локальному серверу LM Studio (`glm-ocr` и `qwen3.8-9b-distill`).
- `POPPLER_PATH`, `PDF_TEST_DIR` - путь к Poppler и папка с контрольными PDF.

> **Памятка для GPU 16 ГБ (RTX 5070 Ti):** при одновременной работе LM Studio и 4-bit `T-Decision-1-4B` загружайте `glm-ocr` и `qwen3.8-9b-distill` с `--parallel 1` (контекст `8192`) и `--gpu 0.85` для `qwen3.8-9b-distill` — пик VRAM всей связки держится в районе `15.0 / 16.3 ГБ` без вытеснения памяти.

---

### 2. Все доступные запуски

#### Боевые сервисы (`src/appeal_processor/services/`)
Запускаются из корня репозитория (убедитесь, что LM Studio запущен и модели загружены):

- **Сервис горячей папки (основной рабочий режим):**
  Мониторит `INPUT_DIR`, последовательно обрабатывает файлы через потокобезопасную очередь, сохраняет XML в `OUTPUT_DIR`, переносит исходник в `PROCESSED_DIR` (или в `ERRORS_DIR` с файлом `<имя>.error.txt` при сбое), пишет лог в `logs/watcher.log`:
  ```bash
  python -m src.appeal_processor.services.watcher
  ```

- **REST API (FastAPI + Swagger UI на `http://127.0.0.1:8000/docs`):**
  Предзагружает активный классификатор (`T-Decision-1` или `KERYX`) при старте, принимает `POST /api/v1/process` с JSON `{"text": "..."}`:
  ```bash
  uvicorn src.appeal_processor.services.api:app --host 0.0.0.0 --port 8000
  ```

- **Веб-демо (Gradio на `http://127.0.0.1:7860`):**
  Интерактивная загрузка PDF, предпросмотр суммаризации, категорий, полей, NER и автоэкспорт XML:
  ```bash
  python -m src.appeal_processor.services.gradio_app
  ```

#### Как остановить запущенный сервис (`watcher`, `api`, `gradio_app`)
- **Если сервис открыт в текущем терминале:** нажмите `Ctrl + C`.
  - Для `watcher` срабатывает перехват `KeyboardInterrupt`: останавливается наблюдатель `Observer`, рабочий поток получает сигнал завершения и до 10 секунд дообрабатывает текущий файл, после чего процесс корректно закрывается.
- **Если сервис запущен в фоне на Windows (PowerShell):**
  1. Посмотрите список процессов Python с полной командой запуска, чтобы не задеть посторонние процессы:
     ```powershell
     Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Select-Object ProcessId, CommandLine
     ```
  2. Остановите нужный процесс по его `ProcessId`:
     ```powershell
     Stop-Process -Id <PID>
     ```
- **Если сервис запущен в фоне на Linux/macOS:**
  ```bash
  pkill -SIGINT -f "src.appeal_processor.services.watcher"
  ```

#### Одиночные и тестовые прогоны (`scripts/`)
- **Одиночный прогон документа -> UTF-16 XML:**
  ```bash
  python -m scripts.run_single
  python -m scripts.run_single --file data/samples/268-5.pdf --dpi 150
  ```
- **Пакетный бенчмарк на 100 контрольных обращениях:**
  Считает метрики `L2/L3/L4`, `NER` и 8 справочных полей, сохраняет ошибки в `logs/classification_errors.json`:
  ```bash
  python -m scripts.run_batch
  ```
- **Тест CPU-распознавания `OCRia-nano-1` (`LiteParse`):**
  Выводит распознанный текст и тайминг одновременно в консоль и в `logs/ocria_ocr.log`. Веса подхватываются из `models/ocria-nano/` *(если папка ещё не скачана, предварительно выполните `LITEPARSE_MODEL_DIR=models lit models pull ocria-nano`)*:
  ```bash
  python -m scripts.run_ocria_ocr
  python -m scripts.run_ocria_ocr data/samples/268-5.pdf
  python -m scripts.run_ocria_ocr --file data/samples/337-9-1.pdf --dpi 300 --format markdown --log logs/ocria_ocr.log
  ```

#### Подготовка и выверка датасетов (`scripts/data_prep/`)
- **Сборка иерархического датасета (`L2/L3/L4` + суммаризация через Qwen):**
  ```bash
  python -m scripts.data_prep.build_hier_dataset --input data/sets_to_learn/appeals_w_cats/appeals_w_cats_1340.json --output data/sets_to_learn/dataset_hier.json
  ```
  *(опционально `--limit N` для пробного прогона).*
- **Извлечение эталонных реквизитов карточки из XML СЭД:**
  ```bash
  python -m scripts.data_prep.create_fields_dataset --input "D:\Обращения\xml_w_fields" --dataset data/sets_to_learn/appeals_w_cats/100_for_test_G.json --output data/sets_to_learn/fields/target_fields_test_100.json
  ```
- **Проверка качества разметки категорий (дубли и формат `xxxx.xxxx.xxxx.xxxx`):**
  ```bash
  python -m scripts.data_prep.check_appeals_w_cats
  python -m scripts.data_prep.check_appeals_w_cats data/sets_to_learn/appeals_w_cats/100_for_test_G.json
  ```
- **Вспомогательные скрипты сборки и слияния корпусов** *(пути входных/выходных файлов настраиваются константами внутри скриптов)*:
  - `python -m scripts.data_prep.form_chel_appeals_w_cats` - сборка JSON с категориями из текстов и `.txt`-файлов разметки.
  - `python -m scripts.data_prep.merge_appeals_w_cats` - слияние двух JSON `appeals_w_cats`.
  - `python -m scripts.data_prep.merge_datasets` - объединение двух иерархических датасетов с дедупликацией по `file_name`.
  - `python -m scripts.data_prep.copy_folders` - копирование подпапок обращений по списку `file_name` из JSON.
  - `python -m scripts.data_prep.extract_cats_to_json` - парсинг таксономии из `data/classifier/classifier_2024.pdf` *(после запуска требуется ручная выверка)*.

#### Анализ дисбаланса и аугментация (`scripts/augmentation/`)
- **Анализ покрытия классов L2–L4 и генерация списка целей для синтеза:**
  ```bash
  python -m scripts.augmentation.analyze_dataset_distribution
  ```
- **Генерация синтетических обращений через LM Studio и сборка `dataset_2930_aug.json`:**
  ```bash
  python -m scripts.augmentation.generate_augmented_dataset
  ```

#### Обучение QLoRA-адаптеров `T-Decision-1` (`src/fine-tuning/`)
Скрипт запускается из корня репозитория (перед обучением выгрузите модели из LM Studio для освобождения ~14 ГБ VRAM):
- **Обучение адаптера иерархии `L2–L4` (`qlora-rawmix`, гибрид `1 340` сырых текстов + `1 590` синтетических суммаризаций):**
  ```bash
  python src/fine-tuning/train_t_decision_qlora.py --use-raw-hierarchy --epochs 1 --batch-size 4 --grad-accum 4 --lr 1.5e-4 --max-train-tokens 1536 --output-dir models/T-Decision-1-4B-qlora-rawmix
  ```
- **Обучение специализированного адаптера для 8 реквизитов СЭД (`qlora-fields`):**
  ```bash
  python src/fine-tuning/train_t_decision_qlora.py --task-mode fields --epochs 2 --batch-size 4 --grad-accum 4 --lr 1.5e-4 --max-train-tokens 1536 --output-dir models/T-Decision-1-4B-qlora-fields
  ```

#### Обучение моделей KERYX (`src/fine-tuning/`, fallback)
Скрипты обучения запускаются из директории `src/fine-tuning/`:
- **Обучение иерархического классификатора (`L2`, `L3` или `L4`):**
  ```bash
  cd src/fine-tuning
  python train_keryx_multi.py --level 4 --dataset_path ../../data/sets_to_learn/dataset_2930_aug.json
  ```
  *(поддерживаются `--output_dir`, `--epochs`, `--batch_size`, `--results_dir`, `--cats2_path`, `--user2_path`).*
- **Обучение классификатора отдельного реквизитного поля СЭД** *(имя поля `FIELD_NAME` задаётся в начале скрипта)*:
  ```bash
  cd src/fine-tuning
  python train_keryx_field.py
  ```
- **Проверка распределения значений поля в `target_fields_v3.json`:**
  ```bash
  cd src/fine-tuning
  python check_distribution.py
  ```

---

## Исходные данные и структура `D:\Обращения`

> **Обозначение суффикса `G`:** датасеты с припиской `G` (`dataset_1340_G.json`, `100_for_test_G.json`) прошли ручную выверку и корректировку меток категорий.  
> **Обогащённый датасет (`dataset_2930_aug.json`):** содержит **2 930** примеров = **1 340** реальных обращений из `dataset_1340_G.json` + **1 590** синтетических обращений (100% покрытие таксономии L4).

| Путь на диске | Объём | Назначение |
|---|---:|---|
| `D:\Обращения\RAW_EXPORTS` | 2 подпапки | Первичные сырые выгрузки: `Обращения январь 2025` (Екатеринбург) и `Челябинск` (исходные архивы PDF и XML) |
| `D:\Обращения\1340_train_appeals` | 1 340 папок | Итоговый отобранный корпус реальных обращений для обучения (`dataset_1340_G.json`) |
| `D:\Обращения\100_test_appeals` | 100 папок | Выделенный контрольный тест для `scripts.run_batch` (`PDF_TEST_DIR`, соответствует `100_for_test_G.json`; с `1340_train_appeals` не пересекается) |
| `D:\Обращения\0_DEMO` | 5 папок | Рабочая горячая папка сервиса `watcher` (`input/`, `output/`, `processed/`, `errors/`, `0_PDFs/`) |
