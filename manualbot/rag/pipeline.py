from __future__ import annotations

from typing import List, Sequence

import numpy as np
import structlog
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from manualbot.config import ManualBotSettings
from manualbot.index.hybrid_index import HybridManualIndex

logger = structlog.get_logger(__name__)


class ManualBotRAG:
    def __init__(self, settings: ManualBotSettings):
        self.settings = settings
        self.embedder = SentenceTransformer(settings.embedding.model_name)
        self.index = HybridManualIndex(settings, dim=self.embedder.get_sentence_embedding_dimension())
        self.client = OpenAI(api_key=settings.openai_api_key.get_secret_value())

    def embed_query(self, query: str) -> np.ndarray:
        return np.array(
            self.embedder.encode(query, normalize_embeddings=True),
            dtype="float32",
        )

    def retrieve(self, question: str, top_k: int = 5) -> List[dict]:
        query_vec = self.embed_query(question)
        return self.index.search(query_vec.tolist(), question, top_k=top_k)

    def _format_context(self, hits: Sequence[dict]) -> str:
        rows = []
        for hit in hits:
            meta = hit.get("metadata", {})
            reference = f"{meta.get('source', 'unknown')} p.{meta.get('page', '?')}"
            rows.append(f"[{reference}] {meta.get('text', '')}")
        return "\n\n".join(rows)

    def answer(self, question: str) -> dict:
        hits = self.retrieve(question, self.settings.rag.max_context_chunks)
        context = self._format_context(hits)
        prompt = (
            "당신은 현대자동차 사용설명서를 바탕으로 답변하는 도우미입니다.\n"
            "아래 컨텍스트만 사용해 질문에 답하고, 반드시 근거 페이지를 [[page:X]] 형식으로 표기하세요.\n"
            "컨텍스트에 정보가 없으면 모른다고 답하세요.\n\n"
            f"컨텍스트:\n{context}\n\n질문: {question}"
        )
        response = self.client.responses.create(
            model=self.settings.rag.llm_model,
            input=prompt,
            temperature=self.settings.rag.temperature,
        )
        content = response.output[0].content[0].text
        confidence = sum(hit.get("score", 0) for hit in hits) / max(len(hits), 1)
        return {"answer": content, "hits": hits, "confidence": confidence}

