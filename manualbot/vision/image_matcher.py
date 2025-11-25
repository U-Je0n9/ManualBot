from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from manualbot.config import ManualBotSettings


@dataclass
class MatchResult:
    candidate_path: Path
    score: float


class ManualImageMatcher:
    def __init__(self, settings: ManualBotSettings, model_name: str = "clip-ViT-B-32"):
        self.settings = settings
        self.model = SentenceTransformer(model_name)

    def _embed_image(self, path: Path) -> np.ndarray:
        image = Image.open(path).convert("RGB")
        return np.array(self.model.encode(image, convert_to_numpy=True, normalize_embeddings=True))

    def match(self, query_image: Path, library_dir: Path, threshold: float = 0.35) -> List[MatchResult]:
        query_vec = self._embed_image(query_image)
        results: List[MatchResult] = []
        for candidate in library_dir.glob("*.jpg"):
            candidate_vec = self._embed_image(candidate)
            score = float(np.dot(query_vec, candidate_vec))
            if score >= threshold:
                results.append(MatchResult(candidate_path=candidate, score=score))
        results.sort(key=lambda r: r.score, reverse=True)
        return results

