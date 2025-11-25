from functools import lru_cache
from typing import Optional

from pydantic import BaseModel, Field, HttpUrl, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class BingSettings(BaseModel):
    api_key: SecretStr = Field(..., description="Bing Web Search API 키")
    endpoint: HttpUrl = Field(
        "https://api.bing.microsoft.com/v7.0/search", description="Bing 검색 엔드포인트"
    )


class OpenSearchSettings(BaseModel):
    host: str = Field("http://localhost:9200", description="OpenSearch 호스트 (http(s)://host:port)")
    username: Optional[str] = None
    password: Optional[SecretStr] = None
    index_name: str = Field("manualbot-hyundai", description="인덱스 이름")
    verify_certs: bool = Field(True, description="SSL 인증서 검증 여부")


class EmbeddingSettings(BaseModel):
    model_name: str = Field("BAAI/bge-m3", description="Sentence Transformers 임베딩 모델명")
    batch_size: int = Field(16, description="임베딩 배치 크기")


class RagSettings(BaseModel):
    llm_model: str = Field("gpt-4o-mini", description="OpenAI 챗 모델명")
    max_context_chunks: int = Field(6, description="RAG에 주입할 청크 개수")
    temperature: float = Field(0.0, ge=0.0, le=2.0)


class ManualBotSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="MANUALBOT_", extra="allow")

    brand: str = Field("hyundai", description="작업 대상 브랜드/제품군")
    data_dir: str = Field("data/manuals", description="로컬 PDF 위치")
    metadata_path: Optional[str] = Field(None, description="모델 메타데이터 CSV 경로")

    bing: BingSettings
    opensearch: OpenSearchSettings = OpenSearchSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    rag: RagSettings = RagSettings()

    openai_api_key: SecretStr = Field(..., description="OpenAI API 키")
    faiss_index_path: str = Field("data/index/faiss.index", description="FAISS 인덱스 경로")
    chunk_token_size: int = Field(700, description="청크 토큰 길이")
    chunk_overlap: int = Field(150, description="청크 슬라이딩 오버랩")
    hybrid_disabled: bool = Field(False, description="True면 OpenSearch 없이 FAISS만 사용")


@lru_cache(maxsize=1)
def get_settings() -> ManualBotSettings:
    """환경 변수를 읽어 캐싱."""
    return ManualBotSettings()  # type: ignore[call-arg]

