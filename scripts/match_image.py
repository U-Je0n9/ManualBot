import argparse
from pathlib import Path

from manualbot.config import get_settings
from manualbot.vision.image_matcher import ManualImageMatcher


def main():
    parser = argparse.ArgumentParser(description="매뉴얼 표지 이미지 매칭")
    parser.add_argument("--query-image", type=Path, required=True)
    parser.add_argument("--library-dir", type=Path, default=Path("data/covers"))
    parser.add_argument("--threshold", type=float, default=0.35)
    args = parser.parse_args()

    matcher = ManualImageMatcher(get_settings())
    matches = matcher.match(args.query_image, args.library_dir, threshold=args.threshold)
    if not matches:
        print("유사한 표지를 찾지 못했습니다.")
        return
    print("유사 매뉴얼 후보:")
    for match in matches:
        print(f"- {match.candidate_path} (score={match.score:.3f})")


if __name__ == "__main__":
    main()

