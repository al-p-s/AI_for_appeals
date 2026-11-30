# AI for Appeals

Система автоматической обработки, распознавания и классификации входящих обращений граждан в администрацию города по **Тематическому классификатору Администрации Президента РФ** (4-уровневая иерархия кодов формата `xxxx.xxxx.xxxx.xxxx`).

Пайплайн принимает на вход скан или PDF-документ (также поддерживаются `JPG`, `PNG`, `BMP`, `TIFF`, `WEBP`), распознаёт текст, формирует краткую суть обращения, выполняет каскадную многоуровневую классификацию (`L2 → L3 → L4`), определяет 8 служебных реквизитов, извлекает сущности (NER) и формирует валидный **UTF-16 XML** для импорта в муниципальную СЭД с привязкой к ведомственным справочникам (`RowID`).

> История перебранных гипотез, ранних моделей и промежуточных экспериментов зафиксирована отдельно в [PROJECT_EVOLUTION_AND_HISTORY.md](PROJECT_EVOLUTION_AND_HISTORY.md).

---

## Архитектура актуального пайплайна

```mermaid
flowchart TD
    IN["Вход: PDF / изображение"] --> OCR1["1. OCR: GLM-OCR (VLM через LM Studio)"]
    OCR1 -->|Успешно| TXT["Распознанный текст (Markdown)"]
    OCR1 -->|Сбой / пусто| OCR2["Fallback: PaddleOCR + EasyOCR"] --> TXT

    TXT --> SUM["2. Суммаризация: Qwen (LM Studio)"]
    SUM --> KERYX["3. Иерархическая классификация KERYX<br/>L2 (21) → L3 (196) → L4 (1 220)"]

    TXT --> FIELDS["4. Классификация 8 реквизитов СЭД<br/>KERYXes_for_fields (CUDA fp16)"]
    TXT --> NER["5. NER: Qwen (3 раздельных JSON-промпта)<br/>ФИО / Контакты / Адрес / Организация (orgs.xml)"]

    KERYX & FIELDS & NER & SUM --> XML["6. Генерация UTF-16 XML для СЭД<br/>(xml_export.py + all_refs / orgs)"]
```

---

## Актуальные модели и стек

| Этап | Модель / движок | Где запускается / хранится | Назначение |
|---|---|---|---|
| **OCR (основной)** | `glm-ocr` (VLM) | LM Studio (`LMSTUDIO_OCR_MODEL`) | Распознавание сканов и PDF с сохранением структуры, таблиц и шапок в Markdown |
| **OCR (резервный)** | `PaddleOCR` + `EasyOCR` | Локально (`text_extraction_paddle.py`) | Автоматический fallback при сбое GLM-OCR + извлечение текстового слоя PDF |
| **Суммаризация и NER** | `qwen/qwen3.5-9b` (семейство Qwen 2.5 / 3.5) | LM Studio (`LMSTUDIO_CHAT_MODEL`) | Выделение сути обращения (1–2 предложения) и 3-этапный NER (персональные данные, адрес, организация-отправитель) |
| **Классификация L2–L4** | **KERYX** (Cross-Encoder на базе `USER2-base`) | `models/KERYX_1340_G/` *(бейзлайн)*<br/>`models/KERYX_2930_aug/` *(новая, на обогащённом датасете)* | Иерархическая multi-label классификация по классификатору АП РФ (PyTorch, CUDA, `fp16`) |
| **Реквизиты карточки (8 полей)** | **KERYXes_for_fields** (8 моделей) | `models/KERYXes_for_fields/` | `AppealKind`, `ConsiderationType`, `DeliveryTypeId`, `ItemID`, `PetitionerCategory`, `PetitionerDistrict`, `RegistrationPlaceId`, `StatusId` |
| **Базовая модель обучения** | `USER2-base` | `models/USER2-base/` | Базовый энкодер для дообучения моделей KERYX |
| **Сервисный слой** | Watchdog + `queue.Queue`, FastAPI, Gradio | `watcher.py`, `api.py`, `src/DEMO/running/app.py` | Горячая папка, REST API, веб-демо |

---

## Структура проекта

```text
AI_for_appeals/
├── configs/
│   └── requirements.txt               # Зависимости Python
├── data/
│   ├── classifier/                    # Справочники АП РФ (cats1-4.json), category_fields.json, XML СЭД (all_refs, orgs)
│   └── sets_to_learn/                 # Обучающие и тестовые датасеты (1340_G, 119_G, augmented, fields)
├── models/
│   ├── KERYX_1340_G/                  # Бейзлайн L2 / L3 / L4 (1 340 реальных обращений)
│   ├── KERYX_2930_aug/                # Новые модели L2 / L3 / L4 (2 930 обращений, 100% покрытие L4)
│   ├── KERYXes_for_fields/            # 8 моделей KERYX для служебных реквизитов СЭД
│   └── USER2-base/                    # Базовая модель для дообучения
├── src/
│   ├── DEMO/                          # Актуальный боевой и демонстрационный контур
│   │   ├── functional/                # keryx_classifier, keryx_REF_classification, qwen_make_summary, qwen_NER_inference, qwen_REF_classification, xml_export
│   │   ├── loading/                   # keryx_loader (lazy + warm start), qwen_loader, REF_fields_loader
│   │   ├── running/                   # run_single.py, run_batch.py, app.py
│   │   ├── text_extraction/           # text_extraction_glm_ocr.py, text_extraction_paddle.py
│   │   ├── logs/                      # Изолированные логи сервисов и бенчмарков
│   │   ├── xmls/                      # Выходные XML одиночного запуска
│   │   ├── paths_config.py            # Централизованная конфигурация путей и LM Studio
│   │   └── logger_config.py           # Настройка логирования
│   ├── augmentation/                  # Анализ распределения классов, генерация синтетики и отчёты СКЦ СПбПУ
│   ├── cats_classification/           # Сборка multi-label иерархических датасетов (build_hier_set_multi.py)
│   ├── evaluation/                    # Скрипты и отчёты оценки OCR (OCR_testing.py, report_*.json)
│   ├── features/                      # Скрипты формирования и выверки датасетов (form_appeals/, fileds_extraction/)
│   └── fine-tuning/                   # Обучение KERYX (train_keryx_multi.py, train_keryx_field.py)
├── watcher.py                         # Сервис горячей папки (Producer-Consumer + Watchdog)
├── api.py                             # FastAPI REST-сервис
├── .env.example                       # Шаблон переменных окружения
├── PROJECT_EVOLUTION_AND_HISTORY.md   # История экспериментов и эволюция архитектуры
└── SERVER_REQUIREMENTS_AND_SPECIFICATION.txt
```

---

## Быстрый старт

### 1. Настройка окружения
Скопируйте шаблон конфигурации и при необходимости переопределите пути к папкам и параметрам LM Studio:
```bash
cp .env.example .env
```
Основные переменные `.env`:
- `HOT_DIR`, `INPUT_DIR`, `OUTPUT_DIR`, `PROCESSED_DIR`, `ERRORS_DIR` — контур горячей папки `watcher.py`.
- `LMSTUDIO_BASE_URL`, `LMSTUDIO_OCR_MODEL`, `LMSTUDIO_CHAT_MODEL` — подключение к локальному серверу LM Studio (по умолчанию `http://127.0.0.1:1234/v1`).
- `POPPLER_PATH`, `TESSERACT_CMD`, `PDF_TEST_DIR` — системные утилиты и папка с тестовыми PDF.

### 2. Режимы запуска

- **Сервис горячей папки (основной рабочий режим):**
  Мониторит `input/`, последовательно обрабатывает файлы через потокобезопасную очередь, сохраняет XML в `output/`, переносит исходник в `processed/` (или в `errors/` с файлом `<имя>.error.txt` при сбое):
  ```bash
  python watcher.py
  ```

- **Одиночный прогон документа:**
  ```bash
  python -m src.DEMO.running.run_single
  ```

- **Пакетный бенчмарк на 100 контрольных обращениях:**
  ```bash
  python -m src.DEMO.running.run_batch
  ```

- **REST API (FastAPI + Swagger UI на `http://127.0.0.1:8000/docs`):**
  ```bash
  uvicorn api:app --host 0.0.0.0 --port 8000
  ```

- **Веб-демо (Gradio на `http://127.0.0.1:7860`):**
  ```bash
  python -m src.DEMO.running.app
  ```

---

## Исходные данные и структура `D:\Обращения`

> **Обозначение суффикса `G`:** датасеты с припиской `G` (`dataset_1340_G.json`, `dataset_119_G.json`, `100_for_test_G.json`) прошли ручную выверку и корректировку меток категорий.  
> **Обогащённый датасет (`dataset_2930_aug.json`):** содержит **2 930** примеров = **1 340** реальных обращений из `dataset_1340_G.json` + **1 590** синтетических обращений (100% покрытие таксономии L4).

| Путь на диске | Объём | Назначение |
|---|---:|---|
| `D:\Обращения\RAW_EXPORTS` | 2 подпапки | Первичные сырые выгрузки: `Обращения январь 2025` (Екатеринбург) и `Челябинск` (исходные архивы PDF и XML) |
| `D:\Обращения\1340_train_appeals` | 1 340 папок | Итоговый отобранный корпус реальных обращений для обучения (`dataset_1340_G.json`; включает все 119 обращений из `dataset_119_G.json`) |
| `D:\Обращения\100_test_appeals` | 100 папок | Выделенный контрольный тест для `run_batch.py` (`PDF_TEST_DIR`, соответствует `100_for_test_G.json`; с `1340_train_appeals` не пересекается) |
| `D:\Обращения\0_DEMO` | 5 папок | Рабочая горячая папка сервиса `watcher.py` (`input/`, `output/`, `processed/`, `errors/`, `0_PDFs/`) |
