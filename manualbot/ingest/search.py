from __future__ import annotations

from typing import Iterable, List, Sequence

import httpx
import structlog

from manualbot.config import ManualBotSettings
from manualbot.utils.model_id import NormalizedModel, normalize_model_id

logger = structlog.get_logger(__name__)


class ManualSearcher:
    """
    Bing Web Search API를 이용해 PDF 매뉴얼 URL만 수집.
    """

    def __init__(self, settings: ManualBotSettings):
        self.settings = settings
        self._client = httpx.Client(
            headers={"Ocp-Apim-Subscription-Key": self.settings.bing.api_key.get_secret_value()}
        )

    def _build_query(self, model: NormalizedModel) -> str:
        return f"{self.settings.brand} {model.normalized} user manual filetype:pdf"

    def search(self, model_ids: Sequence[str], top_k: int = 5) -> List[dict]:
        results = []
        for mid in model_ids:
            normalized = normalize_model_id(mid)
            query = self._build_query(normalized)
            logger.info("searching_manual", query=query)
            resp = self._client.get(
                str(self.settings.bing.endpoint),
                params={"q": query, "count": top_k, "responseFilter": "Webpages"},
                timeout=30,
            )
            resp.raise_for_status()
            payload = resp.json()
            for item in payload.get("webPages", {}).get("value", []):
                if "pdf" not in item.get("url", "").lower():
                    continue
                results.append(
                    {
                        "model_raw": mid,
                        "model_normalized": normalized.normalized,
                        "title": item.get("name"),
                        "snippet": item.get("snippet"),
                        "url": item.get("url"),
                    }
                )
        return results


def search_manual_urls(settings: ManualBotSettings, models: Iterable[str]) -> List[dict]:
    searcher = ManualSearcher(settings)
    return searcher.search(list(models))

