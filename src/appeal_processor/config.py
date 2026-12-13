import os
from pathlib import Path
from dotenv import load_dotenv

# Project root: AI_for_appeals/
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Automatically load .env from project root if present
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(env_key: str, default: Path) -> Path:
    val = os.getenv(env_key)
    if not val:
        return default
    p = Path(val)
    return p if p.is_absolute() else PROJECT_ROOT / p


# Base directories
DATA_DIR: Path = _resolve_path("DATA_DIR", PROJECT_ROOT / "data")
MODELS_DIR: Path = _resolve_path("MODELS_DIR", PROJECT_ROOT / "models")
SAMPLES_DIR: Path = DATA_DIR / "samples"
LOGS_DIR: Path = _resolve_path("LOGS_DIR", PROJECT_ROOT / "logs")
XML_OUTPUT_DIR: Path = _resolve_path("XML_OUTPUT_DIR", PROJECT_ROOT / "output" / "xmls")

# Classifier & Reference dictionaries (data/classifier)
CLASSIFIER_DIR: Path = DATA_DIR / "classifier"
CATS_L1_PATH: Path = CLASSIFIER_DIR / "cats1.json"
CATS_L2_PATH: Path = CLASSIFIER_DIR / "cats2.json"
CATS_L3_PATH: Path = CLASSIFIER_DIR / "cats3.json"
CATS_L4_PATH: Path = CLASSIFIER_DIR / "cats4.json"
FIELDS_CONFIG_PATH: Path = CLASSIFIER_DIR / "category_fields.json"
REFS_XML_PATH: Path = CLASSIFIER_DIR / "all_refs(but_orgs).xml"
ORGS_XML_PATH: Path = CLASSIFIER_DIR / "orgs.xml"

# Classifier backend ("tdecision" | "keryx")
CLASSIFIER_BACKEND: str = os.getenv("CLASSIFIER_BACKEND", "tdecision").strip().lower()

# Model checkpoints (models/)
KERYX_BASE_DIR: Path = _resolve_path("KERYX_BASE_DIR", MODELS_DIR / "KERYX_2930_aug")
KERYX_PATH_L2: Path = KERYX_BASE_DIR / "L2"
KERYX_PATH_L3: Path = KERYX_BASE_DIR / "L3"
KERYX_PATH_L4: Path = KERYX_BASE_DIR / "L4"

KERYX_FIELDS_DIR_TEMPLATE: str = str(MODELS_DIR / "KERYXes_for_fields" / "KERYX_field_{}")

# T-Decision-1-4B + Multi-Adapter QLoRA
TDECISION_MODEL_DIR: Path = _resolve_path("TDECISION_MODEL_DIR", MODELS_DIR / "T-Decision-1-4B")
TDECISION_ADAPTER_DIR: Path = _resolve_path("TDECISION_ADAPTER_DIR", MODELS_DIR / "T-Decision-1-4B-qlora-rawmix")
TDECISION_HIERARCHY_ADAPTER_DIR: Path = _resolve_path(
    "TDECISION_HIERARCHY_ADAPTER_DIR", TDECISION_ADAPTER_DIR
)
TDECISION_FIELDS_ADAPTER_DIR: Path = _resolve_path(
    "TDECISION_FIELDS_ADAPTER_DIR", MODELS_DIR / "T-Decision-1-4B-qlora-fields"
)
TDECISION_LOAD_IN_4BIT: bool = os.getenv("TDECISION_LOAD_IN_4BIT", "true").strip().lower() in ("1", "true", "yes")
TDECISION_REL_THRESHOLD_L2: float = float(os.getenv("TDECISION_REL_THRESHOLD_L2", "0.8"))
TDECISION_REL_THRESHOLD_L3: float = float(os.getenv("TDECISION_REL_THRESHOLD_L3", "0.8"))
TDECISION_REL_THRESHOLD_L4: float = float(os.getenv("TDECISION_REL_THRESHOLD_L4", "0.8"))

# Hot folder (watcher)
HOT_DIR: Path = _resolve_path("HOT_DIR", Path(r"D:\Обращения\0_DEMO"))
INPUT_DIR: Path = _resolve_path("INPUT_DIR", HOT_DIR / "input")
OUTPUT_DIR: Path = _resolve_path("OUTPUT_DIR", HOT_DIR / "output")
PROCESSED_DIR: Path = _resolve_path("PROCESSED_DIR", HOT_DIR / "processed")
ERRORS_DIR: Path = _resolve_path("ERRORS_DIR", HOT_DIR / "errors")

# Testing & Batch evaluation datasets
TEST_DATASET_PATH: Path = DATA_DIR / "sets_to_learn" / "appeals_w_cats" / "100_for_test_G.json"
TARGET_FIELDS_PATH: Path = DATA_DIR / "sets_to_learn" / "fields" / "target_fields_test_100.json"
PDF_TEST_DIR: Path = _resolve_path("PDF_TEST_DIR", Path(r"D:\Обращения\100_test_appeals"))
ERRORS_OUTPUT_PATH: Path = LOGS_DIR / "classification_errors.json"
DEFAULT_TEST_PDF: Path = _resolve_path("DEFAULT_TEST_PDF", SAMPLES_DIR / "337-9-1.pdf")

# Log files (centralized log file paths for services and scripts)
RUN_SINGLE_LOG_PATH: Path = _resolve_path("RUN_SINGLE_LOG_PATH", LOGS_DIR / "run_single.log")
RUN_BATCH_LOG_PATH: Path = _resolve_path("RUN_BATCH_LOG_PATH", LOGS_DIR / "run_batch.log")
WATCHER_LOG_PATH: Path = _resolve_path("WATCHER_LOG_PATH", LOGS_DIR / "watcher.log")
APP_LOG_PATH: Path = _resolve_path("APP_LOG_PATH", LOGS_DIR / "gradio_app.log")
API_LOG_PATH: Path = _resolve_path("API_LOG_PATH", LOGS_DIR / "api.log")

# LM Studio API configuration
LMSTUDIO_BASE_URL: str = os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1")
LMSTUDIO_OCR_MODEL: str = os.getenv("LMSTUDIO_OCR_MODEL", os.getenv("LMSTUDIO_MODEL", "glm-ocr"))
LMSTUDIO_CHAT_MODEL: str = os.getenv("LMSTUDIO_CHAT_MODEL", "qwen3.8-9b-distill")
