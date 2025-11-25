import re
from dataclasses import dataclass

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class NormalizedModel:
    raw: str
    normalized: str


def normalize_model_id(model_id: str) -> NormalizedModel:
    """
    현대차 모델번호를 정규화.

    - 공백/하이픈 제거
    - 대문자 변환
    - 영숫자 외 제거
    """
    if not model_id:
        raise ValueError("Model id is empty")

    tokens = TOKEN_PATTERN.findall(model_id)
    normalized = "".join(tokens).upper()
    if not normalized:
        raise ValueError(f"모델번호 정규화 실패: {model_id}")
    return NormalizedModel(raw=model_id, normalized=normalized)

