# Standalone OCR test script using LlamaIndex LiteParse + ocria-nano-1 from models/ocria-nano
# 
# Примеры использования:
# python -m scripts.run_ocria_ocr
# python -m scripts.run_ocria_ocr path/to/doc.pdf
# python -m scripts.run_ocria_ocr --file data/samples/268-5.pdf --dpi 300 --format markdown

import argparse
import logging
import os
from pathlib import Path
import sys
import time

from src.appeal_processor.config import DEFAULT_TEST_PDF, LOGS_DIR, MODELS_DIR
from src.appeal_processor.logging_config import setup_logging

os.environ.setdefault("LITEPARSE_MODEL_DIR", str(MODELS_DIR))

from liteparse import LiteParse, models

logger = logging.getLogger(__name__)


def extract_output_text(result, output_format: str) -> str:
    if output_format == "markdown":
        pages_md = [p.markdown for p in result.pages if getattr(p, "markdown", None)]
        if pages_md:
            return "\n\n".join(pages_md).strip()
    return (result.text or "").strip()


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run OCRia-nano-1 (LiteParse) on a PDF and print/log text")
    parser.add_argument("file_pos", nargs="?", type=Path, default=None, help="Optional PDF path (positional)")
    parser.add_argument("--file", type=Path, default=DEFAULT_TEST_PDF, help="Path to PDF file")
    parser.add_argument("--dpi", type=int, default=300, help="DPI for rendering (default: 300)")
    parser.add_argument("--format", choices=["text", "markdown"], default="text", help="Output format")
    parser.add_argument("--log", type=Path, default=LOGS_DIR / "ocria_ocr.log", help="Log file path")
    args = parser.parse_args()

    setup_logging(args.log, console=True)
    pdf_path = Path(args.file_pos if args.file_pos is not None else args.file)

    if not pdf_path.exists():
        raise FileNotFoundError(f"File not found: {pdf_path}")

    installed = [m for m in models.list() if m.name == "ocria-nano"]
    model_info = installed[0].path if installed else "not found"

    logger.info("=" * 60)
    logger.info(f"OCRia-nano-1 test started: {pdf_path}")
    logger.info(f"LITEPARSE_MODEL_DIR: {os.environ.get('LITEPARSE_MODEL_DIR')}")
    logger.info(f"Installed ocria-nano path: {model_info}")
    logger.info(f"DPI: {args.dpi} | Format: {args.format}")

    t0 = time.perf_counter()
    lp = LiteParse(
        ocr_enabled=True,
        ocr_backend="ocria-nano",
        dpi=args.dpi,
        output_format=args.format,
        quiet=True,
    )
    result = lp.parse(pdf_path)
    elapsed = time.perf_counter() - t0

    text = extract_output_text(result, args.format)
    page_count = result.total_pages or len(result.pages)

    logger.info(f"Finished in {elapsed:.2f}s | Pages: {page_count} | Symbols: {len(text)}")
    logger.info("=" * 20 + " OCRIA-NANO TEXT " + "=" * 20)
    logger.info(f"\n{text}\n")
    logger.info("=" * 57)


if __name__ == "__main__":
    main()
