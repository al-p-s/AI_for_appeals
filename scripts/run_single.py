# single run of full appeal-processing pipeline
# OCR (GLM-OCR + PaddleOCR fallback) -> summarization -> L2/L3/L4 -> reference fields -> NER -> XML

import argparse
import logging
from pathlib import Path

from src.appeal_processor.config import DEFAULT_TEST_PDF, RUN_SINGLE_LOG_PATH
from src.appeal_processor.integrations.xml_export import build_xml_from_results
from src.appeal_processor.logging_config import setup_logging
from src.appeal_processor.pipeline.core import process_file

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run appeal processing pipeline on a single document")
    parser.add_argument("--file", type=Path, default=DEFAULT_TEST_PDF, help="Path to PDF or image file")
    parser.add_argument("--dpi", type=int, default=150, help="DPI for PDF rendering")
    args = parser.parse_args()

    setup_logging(RUN_SINGLE_LOG_PATH)
    pdf_path = Path(args.file)

    logger.info("=" * 55)
    logger.info(f"Inference on: {pdf_path}")

    if not pdf_path.exists():
        raise FileNotFoundError(f"File not found: {pdf_path}")

    result = process_file(pdf_path, dpi=args.dpi)
    out_xml = build_xml_from_results(
        result.summary, result.l4_codes, result.fields, result.entities, pdf_path.name
    )
    logger.info(f"XML file generated: {out_xml}")
    logger.info("Done")


if __name__ == "__main__":
    main()
