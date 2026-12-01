# AI for Appeals

Система автоматической обработки, распознавания и классификации входящих обращений граждан в администрацию города по **Тематическому классификатору Администрации Президента РФ** (4-уровневая иерархия кодов формата `xxxx.xxxx.xxxx.xxxx`).

Пайплайн принимает скан или PDF-документ (`PDF`, `JPG`, `PNG`, `BMP`, `TIFF`, `WEBP`), распознаёт текст, формирует краткую суть обращения, выполняет каскадную многоуровневую классификацию (`L2 → L3 → L4`), определяет 8 служебных реквизитов, извлекает сущности (NER) и формирует валидный **UTF-16 XML** для импорта в муниципальную СЭД с привязкой к ведомственным справочникам (`RowID`).

> Подробная документация:
> - [docs/PROJECT_EVOLUTION_AND_HISTORY.md](docs/PROJECT_EVOLUTION_AND_HISTORY.md) — история экспериментов, метрики и эволюция архитектуры
> - [docs/ACTION_PLAN.md](docs/ACTION_PLAN.md) — план ближайших экспериментов и доработок
> - [docs/SERVER_REQS_AND_SPEC.txt](docs/SERVER_REQS_AND_SPEC.txt) — спецификация моделей и требования к серверу

---

## Архитектура и интеграция с СЭД

Архитектура разделена на три слоя: **входящие сервисы** (`services`), **ядро обработки** (`pipeline` + `loaders`) и **исходящие интеграции** (`integrations`). Основной сценарий внедрения — асинхронный поток через горячую папку: сканы поступают в `input/`, обрабатываются в очереди без ожидания в UI оператора, и в СЭД создаётся черновик карточки (через XML-выгрузку или клиент API СЭД).

```mermaid
flowchart LR
    subgraph IN["Входящие каналы (src/appeal_processor/services)"]
        W["watcher.py\nГорячая папка (основной)"]
        A["api.py\nREST API (FastAPI)"]
        G["gradio_app.py\nВеб-демо (Gradio)"]
    end

    subgraph CORE["Ядро пайплайна (src/appeal_processor/pipeline)"]
        OCR["1. OCR: GLM-OCR (LM Studio)\n+ fallback PaddleOCR / EasyOCR"]
        SUM["2. Суммаризация: Qwen"]
        KERYX["3. Иерархия KERYX\nL2 (21) → L3 (196) → L4 (1 220)"]
        FIELDS["4. 8 реквизитов СЭД\nKERYXes_for_fields (fp16)"]
        NER["5. NER: Qwen (3 JSON-промпта)\n+ orgs.xml и постобработка"]
        OCR --> SUM --> KERYX
        OCR --> FIELDS & NER
    end

    subgraph OUT["Интеграция с СЭД (src/appeal_processor/integrations)"]
        XML["xml_export.py\nUTF-16 XML + RowID"]
        SED["[будущее] API СЭД\nсоздание карточки в «Черновиках»"]
    end

    W & A & G --> OCR
    KERYX & FIELDS & NER --> XML
    KERYX & FIELDS & NER -.-> SED
```

---

## Актуальные модели и стек

| Этап | Модель / движок | Где запускается / хранится | Назначение |
|---|---|---|---|
| **OCR (основной)** | `glm-ocr` (VLM) | LM Studio (`LMSTUDIO_OCR_MODEL`) | Распознавание сканов и PDF с сохранением структуры, таблиц и шапок в Markdown |
| **OCR (резервный)** | `PaddleOCR` + `EasyOCR` | Локально (`ocr_paddle.py`) | Автоматический fallback при сбое GLM-OCR + извлечение текстового слоя PDF |
| **Суммаризация и NER** | `qwen/qwen3.5-9b` (семейство Qwen 3.5 / 3.8) | LM Studio (`LMSTUDIO_CHAT_MODEL`) | Выделение сути обращения (1–2 предложения) и 3-этапный NER (персональные данные, адрес, организация-отправитель) |
| **Классификация L2–L4** | **KERYX** (Cross-Encoder на базе `USER2-base`) | `models/KERYX_1340_G/` *(бейзлайн)*<br/>`models/KERYX_2930_aug/` *(обогащённый датасет)* | Иерархическая multi-label классификация по классификатору АП РФ (PyTorch, CUDA, `fp16`) |
| **Реквизиты карточки (8 полей)** | **KERYXes_for_fields** (8 моделей) | `models/KERYXes_for_fields/` | `AppealKind`, `ConsiderationType`, `DeliveryTypeId`, `ItemID`, `PetitionerCategory`, `PetitionerDistrict`, `RegistrationPlaceId`, `StatusId` |
| **Базовая модель обучения** | `USER2-base` | `models/USER2-base/` | Базовый энкодер для дообучения моделей KERYX |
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
├── docs/                              # Документация проекта и спецификации
│   ├── ACTION_PLAN.md
│   ├── PROJECT_EVOLUTION_AND_HISTORY.md
│   └── SERVER_REQS_AND_SPEC.txt
│
├── data/
│   ├── classifier/                    # Справочники АП РФ (cats1-4.json), category_fields.json, XML СЭД (all_refs, orgs)
│   ├── samples/                       # Тестовые PDF-примеры (268-5.pdf, 337-9-1.pdf)
│   └── sets_to_learn/                 # Обучающие, аугментированные и тестовые датасеты (1340_G, 2930_aug, fields, 100_test)
│
├── models/                            # Чекпоинты KERYX и базовая USER2-base (не отслеживается git)
│
├── src/
│   ├── appeal_processor/              # Основной сервис и ядро пайплайна
│   │   ├── config.py                  # Централизованная конфигурация путей и LM Studio
│   │   ├── logging_config.py          # Настройка логирования
│   │   ├── loaders/                   # keryx_loader (lazy + warm start), qwen_loader
│   │   ├── pipeline/                  # core (AppealResult), ocr_glm, ocr_paddle, summarizer, classifier, field_classifier, ner
│   │   ├── integrations/              # xml_export (экспорт UTF-16 XML для СЭД; задел под API СЭД)
│   │   └── services/                  # watcher.py, api.py, gradio_app.py
│   │
│   └── fine-tuning/                   # Скрипты обучения KERYX (train_keryx_multi.py, train_keryx_field.py)
│
└── scripts/                           # Единичные CLI-прогоны и офлайн-подготовка данных
    ├── run_single.py                  # Одиночный прогон документа -> XML
    ├── run_batch.py                   # Пакетный бенчмарк на 100 контрольных обращениях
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
- `HOT_DIR`, `INPUT_DIR`, `OUTPUT_DIR`, `PROCESSED_DIR`, `ERRORS_DIR` — контур горячей папки `watcher`.
- `KERYX_BASE_DIR` — активное поколение классификатора (например, `models/KERYX_2930_aug` или `models/KERYX_1340_G`).
- `LMSTUDIO_BASE_URL`, `LMSTUDIO_OCR_MODEL`, `LMSTUDIO_CHAT_MODEL` — подключение к локальному серверу LM Studio (по умолчанию `http://127.0.0.1:1234/v1`).
- `POPPLER_PATH`, `PDF_TEST_DIR` — путь к Poppler и папка с контрольными PDF.

### 2. Режимы запуска

- **Сервис горячей папки (основной рабочий режим):**
  Мониторит `input/`, последовательно обрабатывает файлы через потокобезопасную очередь, сохраняет XML в `output/`, переносит исходник в `processed/` (или в `errors/` с файлом `<имя>.error.txt` при сбое):
  ```bash
  python -m src.appeal_processor.services.watcher
  ```

- **REST API (FastAPI + Swagger UI на `http://127.0.0.1:8000/docs`):**
  ```bash
  uvicorn src.appeal_processor.services.api:app --host 0.0.0.0 --port 8000
  ```

- **Веб-демо (Gradio на `http://127.0.0.1:7860`):**
  ```bash
  python -m src.appeal_processor.services.gradio_app
  ```

- **Одиночный прогон документа:**
  ```bash
  python -m scripts.run_single
  python -m scripts.run_single --file data/samples/268-5.pdf
  ```

- **Пакетный бенчмарк на 100 контрольных обращениях:**
  ```bash
  python -m scripts.run_batch
  ```

- **Обучение моделей KERYX** (запускается из `src/fine-tuning/`):
  ```bash
  cd src/fine-tuning
  python train_keryx_multi.py --level 4 --dataset_path ../../data/sets_to_learn/dataset_2930_aug.json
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
