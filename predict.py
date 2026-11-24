"""새 그림 한 점(또는 여러 점)을 진품/위작으로 판정합니다 (패치 다수결).

사용법:  python predict.py 그림.jpg [그림2.jpg ...] [--model svm|knn] [--grid 4]
먼저 python train.py 로 models/ 를 만들어 두어야 합니다.
"""
import argparse
from pathlib import Path

from art_auth.features import extract_patch_features
from art_auth.model import ArtClassifier


def main():
    ap = argparse.ArgumentParser(description="OpenCV 그림 진품/위작 판정")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", choices=["svm", "knn"], default="svm")
    ap.add_argument("--grid", type=int, default=4)
    args = ap.parse_args()

    clf = ArtClassifier.load(Path(__file__).parent / "models", kind=args.model)
    for img in args.images:
        patches = extract_patch_features(img, args.grid)
        ratio = float(clf.predict(patches).mean())
        verdict = "위작(Forgery)" if ratio > 0.5 else "진품(Genuine)"
        print(f"{img}: {verdict}  (위작으로 판정된 패치 {ratio:.0%})")


if __name__ == "__main__":
    main()
