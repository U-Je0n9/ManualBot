import argparse
import csv
from pathlib import Path

import structlog

from manualbot.config import get_settings
from manualbot.index.hybrid_index import HybridManualIndex
from manualbot.ingest.pdf_processor import build_pdf_metadata
from manualbot.ingest.text_extractor import HyundaiTextExtractor

logger = structlog.get_logger(__name__)


def load_models(csv_path: Path):
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            yield row["model_id"]


def main():
    parser = argparse.ArgumentParser(description="현대차 매뉴얼 인덱싱")
    parser.add_argument("--model-list", type=Path, required=True, help="모델 ID CSV (model_id 컬럼)")
    args = parser.parse_args()

    settings = get_settings()
    extractor = HyundaiTextExtractor(settings)
    hybrid_index = HybridManualIndex(settings, dim=extractor.embedder.get_sentence_embedding_dimension())

    models = list(load_models(args.model_list))
    logger.info("models_loaded", count=len(models))

    data_dir = Path(settings.data_dir)
    if not Path(settings.data_dir).exists():
        raise FileNotFoundError(f"{settings.data_dir} 디렉터리가 존재하지 않습니다. 매뉴얼 PDF를 먼저 배치하세요.")

    all_docs = []
    for pdf_path in data_dir.glob("*.pdf"):
        meta = build_pdf_metadata(pdf_path, models)
        if not meta:
            continue
        chunks = extractor.extract(pdf_path, meta["model_normalized"])
        enriched = extractor.embed_chunks(chunks)
        for doc in enriched:
            doc["metadata"] |= {"source": meta["file_name"], "page": doc["metadata"]["page"]}
        all_docs.extend(enriched)

    extractor.embedder  # ensure model loaded before indexing
    if not all_docs:
        logger.warning("no_documents_indexed")
        return

    hybrid_index.index_documents(all_docs)
    logger.info("ingest_completed", documents=len(all_docs))


if __name__ == "__main__":
    main()

