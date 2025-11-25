from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Optional

import fitz  # PyMuPDF
import structlog

from manualbot.utils.model_id import normalize_model_id

logger = structlog.get_logger(__name__)


def compute_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_in_pdf(pdf_path: Path, candidate_models: Iterable[str]) -> Optional[str]:
    """
    PDF 텍스트에 모델번호가 존재하는지 확인.
    """
    normalized = [normalize_model_id(mid).normalized for mid in candidate_models]
    doc = fitz.open(pdf_path)
    try:
        for page in doc:
            text = page.get_text().upper()
            for mid in normalized:
                if mid in text:
                    return mid
    finally:
        doc.close()
    return None


def build_pdf_metadata(pdf_path: Path, models: Iterable[str]) -> Optional[dict]:
    if not pdf_path.exists():
        logger.warning("pdf_missing", path=str(pdf_path))
        return None

    normalized = verify_model_in_pdf(pdf_path, models)
    if not normalized:
        logger.warning("model_not_found", path=str(pdf_path))
        return None

    meta = {
        "path": str(pdf_path),
        "file_name": pdf_path.name,
        "md5": compute_md5(pdf_path),
        "model_normalized": normalized,
    }
    logger.info("pdf_verified", meta=meta)
    return meta

