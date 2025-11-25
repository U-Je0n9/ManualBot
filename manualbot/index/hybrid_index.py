from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

import faiss
import numpy as np
import structlog
from opensearchpy import OpenSearch, RequestsHttpConnection

from manualbot.config import ManualBotSettings

logger = structlog.get_logger(__name__)


class HybridManualIndex:
    def __init__(self, settings: ManualBotSettings, dim: int):
        self.settings = settings
        self.dim = dim
        self.faiss_index = self._load_or_create_faiss(settings.faiss_index_path, dim)
        self.opensearch = None if settings.hybrid_disabled else self._create_opensearch_client()

    def _create_opensearch_client(self) -> OpenSearch:
        auth = None
        if self.settings.opensearch.username and self.settings.opensearch.password:
            auth = (
                self.settings.opensearch.username,
                self.settings.opensearch.password.get_secret_value(),
            )

        client = OpenSearch(
            hosts=[self.settings.opensearch.host],
            http_auth=auth,
            use_ssl=self.settings.opensearch.host.startswith("https"),
            verify_certs=self.settings.opensearch.verify_certs,
            connection_class=RequestsHttpConnection,
        )
        self._ensure_index(client)
        return client

    def _ensure_index(self, client: OpenSearch) -> None:
        index_name = self.settings.opensearch.index_name
        if client.indices.exists(index=index_name):
            return
        body = {
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "text": {"type": "text"},
                    "model": {"type": "keyword"},
                    "page": {"type": "integer"},
                    "source": {"type": "keyword"},
                }
            },
        }
        client.indices.create(index=index_name, body=body)
        logger.info("opensearch_index_created", name=index_name)

    def _load_or_create_faiss(self, path: str, dim: int):
        idx_path = Path(path)
        if idx_path.exists():
            logger.info("faiss_load", path=str(idx_path))
            return faiss.read_index(str(idx_path))
        logger.info("faiss_create", path=str(idx_path))
        return faiss.IndexFlatIP(dim)

    def _persist_faiss(self) -> None:
        idx_path = Path(self.settings.faiss_index_path)
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss_index, str(idx_path))
        logger.info("faiss_saved", path=str(idx_path))

    def index_documents(self, documents: Sequence[Dict]) -> None:
        if not documents:
            return

        vectors = np.array([doc["embedding"] for doc in documents], dtype="float32")
        metas = [doc["metadata"] | {"text": doc["text"]} for doc in documents]
        self.faiss_index.add(vectors)

        if self.opensearch:
            bulk_body = []
            for meta in metas:
                bulk_body.append({"index": {"_index": self.settings.opensearch.index_name}})
                bulk_body.append(meta)
            body = "\n".join(json.dumps(line, ensure_ascii=False) for line in bulk_body) + "\n"
            self.opensearch.bulk(body=body)

        self._persist_faiss()
        logger.info("indexed_documents", count=len(documents))

    def search(self, embedding: List[float], query_text: str, top_k: int = 5) -> List[dict]:
        faiss_scores, faiss_ids = self.faiss_index.search(np.array([embedding], dtype="float32"), top_k)
        faiss_hits = [
            {
                "score": float(score),
                "metadata": {"faiss_id": int(idx)},
            }
            for score, idx in zip(faiss_scores[0], faiss_ids[0])
            if idx != -1
        ]

        text_hits: List[dict] = []
        if self.opensearch:
            res = self.opensearch.search(
                index=self.settings.opensearch.index_name,
                body={
                    "size": top_k,
                    "query": {"multi_match": {"query": query_text, "fields": ["text^2", "model"]}},
                },
            )
            for hit in res["hits"]["hits"]:
                text_hits.append(
                    {
                        "score": hit["_score"],
                        "metadata": hit["_source"],
                    }
                )

        combined = faiss_hits + text_hits
        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined[:top_k]

