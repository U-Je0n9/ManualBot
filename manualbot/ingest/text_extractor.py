from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import fitz
import structlog
from sentence_transformers import SentenceTransformer

from manualbot.config import ManualBotSettings

logger = structlog.get_logger(__name__)


@dataclass
class TextChunk:
    text: str
    metadata: dict


class HyundaiTextExtractor:
    def __init__(self, settings: ManualBotSettings):
        self.settings = settings
        self.embedder = SentenceTransformer(settings.embedding.model_name)

    def extract(self, pdf_path: Path, model_normalized: str) -> List[TextChunk]:
        doc = fitz.open(pdf_path)
        chunks: List[TextChunk] = []
        token_budget = self.settings.chunk_token_size
        overlap = self.settings.chunk_overlap

        def chunk_text(text: str) -> Iterable[str]:
            tokens = text.split()
            if not tokens:
                return []
            start = 0
            while start < len(tokens):
                end = min(len(tokens), start + token_budget)
                yield " ".join(tokens[start:end])
                if end == len(tokens):
                    break
                start = max(end - overlap, 0)

        try:
            for page_idx, page in enumerate(doc):
                raw_text = page.get_text().strip()
                if not raw_text:
                    continue
                for chunk in chunk_text(raw_text):
                    chunks.append(
                        TextChunk(
                            text=chunk,
                            metadata={
                                "model": model_normalized,
                                "page": page_idx + 1,
                                "source": str(pdf_path),
                            },
                        )
                    )
        finally:
            doc.close()

        logger.info("chunks_created", file=str(pdf_path), count=len(chunks))
        return chunks

    def embed_chunks(self, chunks: List[TextChunk]) -> List[dict]:
        texts = [c.text for c in chunks]
        vectors = self.embedder.encode(texts, batch_size=self.settings.embedding.batch_size, normalize_embeddings=True)
        enriched = []
        for chunk, vector in zip(chunks, vectors):
            enriched.append(
                {
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "embedding": vector.tolist(),
                }
            )
        return enriched

