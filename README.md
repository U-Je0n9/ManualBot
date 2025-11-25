# ManualBot (Hyundai Edition)

현대자동차 사용설명서를 대상으로 **검색 → 인덱싱 → QA → 이미지 매칭**까지 확인할 수 있는 PoC 코드입니다. PDF 다운로드는 포함하지 않았으며, 이미 확보한 매뉴얼 파일을 `data/manuals/` 아래에 두고 실행하는 흐름을 가정합니다.

## 구성 요소

```
ManualBot/
├─ manualbot/
│  ├─ config.py                # 환경 변수/비밀키 로더
│  ├─ utils/model_id.py        # 모델번호 정규화
│  ├─ ingest/
│  │  ├─ search.py             # Bing API 기반 PDF URL 탐색
│  │  ├─ pdf_processor.py      # 로컬 PDF 검증 + 메타데이터 추출
│  │  └─ text_extractor.py     # PyMuPDF 텍스트 추출 및 청크화
│  ├─ index/hybrid_index.py    # OpenSearch + FAISS 하이브리드 인덱스
│  ├─ rag/pipeline.py          # Retriever + LLM QA 파이프라인
│  └─ vision/image_matcher.py  # CLIP/SigLIP 임베딩 유사도
└─ scripts/
   ├─ ingest_hyundai.py        # 현대차 모델 ingest & 인덱싱
   ├─ run_qa.py                # 질의응답 예시
   └─ match_image.py           # 표지 이미지 매칭 예시
```

## 빠른 시작

1. **환경 변수 세팅**

   ```bash
   cp env.example .env
   # .env 파일에 Bing API 키, OpenAI 키, OpenSearch 접속 정보 등 입력
   ```

2. **의존성 설치**

   ```bash
   pip install -e .
   ```

3. **현대차 매뉴얼 준비**

   `data/manuals/` 폴더를 만들고 수동으로 다운로드한 PDF를 배치합니다. 파일명은 `HYUNDAI_<MODEL>.pdf` 형태를 추천합니다.

4. **인덱싱 파이프라인 실행**

   ```bash
   python scripts/ingest_hyundai.py --model-list data/models.csv
   ```

5. **QA 실행**

   ```bash
   python scripts/run_qa.py --question "에러코드 P0300 의미 알려줘"
   ```

6. **이미지 유사도 테스트**

   ```bash
   python scripts/match_image.py --query-image samples/sonata.jpg
   ```

## 참고 사항

- Bing 검색 단계는 URL 목록만 수집하며, PDF 다운로드는 사용자가 직접 수행해야 합니다.
- OpenSearch가 없다면 `.env`에서 비활성화하고 FAISS 단독 모드(`HYBRID_DISABLED=1`)로 테스트할 수 있습니다.
- CLIP/SigLIP 모델은 처음 실행 시 자동 다운로드되므로 네트워크 환경을 확인하세요.
- PoC용 코드로, 예외 처리나 대규모 배포용 최적화는 최소화되어 있습니다.

