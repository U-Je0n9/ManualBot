import argparse

from manualbot.config import get_settings
from manualbot.rag.pipeline import ManualBotRAG


def main():
    parser = argparse.ArgumentParser(description="ManualBot QA 실행")
    parser.add_argument("--question", required=True)
    args = parser.parse_args()

    settings = get_settings()
    rag = ManualBotRAG(settings)
    result = rag.answer(args.question)

    print("답변:", result["answer"])
    print("신뢰도:", f"{result['confidence']:.2f}")
    print("상위 근거:")
    for hit in result["hits"]:
        meta = hit.get("metadata", {})
        print(f"- {meta.get('source')} / p.{meta.get('page')} (score={hit.get('score'):.3f})")


if __name__ == "__main__":
    main()

