"""학습 + Leave-One-Painting-Out 교차검증.

표본이 10점뿐이라 그림 한 점씩 빼고 나머지 9점으로 학습해 그 한 점을 맞히는 방식으로 평가합니다.
두 가지 모드를 비교합니다.
  - whole : 그림 1점 = 특징 벡터 1개
  - patch : 그림을 4x4 패치로 쪼개 패치마다 학습, 판정은 패치 다수결
    (빠진 그림의 패치는 학습에 절대 섞이지 않습니다 — 그림 단위로 분리)
마지막에 전체 10점으로 다시 학습해 models/ 에 저장합니다.

사용법:  python train.py [--grid 4]
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from art_auth.features import extract_features, extract_patch_features
from art_auth.model import LABELS, ArtClassifier

ROOT = Path(__file__).parent
DATA = ROOT / "data"


def list_images():
    paths, labels = [], []
    for label_id, name in LABELS.items():
        for p in sorted((DATA / name).glob("*.jpg")):
            paths.append(p)
            labels.append(label_id)
    return paths, np.array(labels)


def vote(clf, feats):
    """패치 예측의 다수결. 반환: (라벨, 위작 패치 비율)"""
    p = clf.predict(feats)
    ratio = float(p.mean())
    return int(ratio > 0.5), ratio


def evaluate(mode, kind, per_image, y):
    """per_image[i]: 그림 i의 특징 (1, d) 또는 (패치수, d)."""
    preds, ratios = [], []
    for i in range(len(y)):
        tr = [j for j in range(len(y)) if j != i]
        X = np.concatenate([per_image[j] for j in tr])
        Y = np.concatenate([np.full(len(per_image[j]), y[j]) for j in tr])
        clf = ArtClassifier(kind=kind, k=5 if mode == "patch" else 3).fit(X, Y)
        lab, ratio = vote(clf, per_image[i])
        preds.append(lab)
        ratios.append(ratio)
    return np.array(preds), np.array(ratios)


def print_report(title, paths, y, preds, ratios, mode):
    acc = (preds == y).mean()
    cm = np.zeros((2, 2), int)
    for t, p in zip(y, preds):
        cm[t, p] += 1
    print(f"[{title}] 정확도 = {acc:.0%}")
    print("            예측:진품  예측:위작")
    print(f"  실제:진품   {cm[0,0]:>6}  {cm[0,1]:>8}")
    print(f"  실제:위작   {cm[1,0]:>6}  {cm[1,1]:>8}")
    for p, t, pr, r in zip(paths, y, preds, ratios):
        extra = f"  (위작 패치 {r:.0%})" if mode == "patch" else ""
        print(f"    {'O' if t == pr else 'X'} {p.name:<16} 실제={LABELS[t]:<8} 예측={LABELS[pr]}{extra}")
    print()
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=4, help="패치 격자 크기 (기본 4 → 16패치)")
    args = ap.parse_args()

    paths, y = list_images()
    print(f"데이터: {len(y)}점 (진품 {np.sum(y == 0)}, 위작 {np.sum(y == 1)})\n")
    feats = {
        "whole": [extract_features(p)[None, :] for p in paths],
        "patch": [extract_patch_features(p, args.grid) for p in paths],
    }

    rows, summary = [], []
    for mode in ("whole", "patch"):
        for kind in ("svm", "knn"):
            preds, ratios = evaluate(mode, kind, feats[mode], y)
            acc = print_report(f"{mode} / {kind.upper()}", paths, y, preds, ratios, mode)
            summary.append((mode, kind, acc))
            rows += [[mode, kind, p.name, LABELS[t], LABELS[pr], f"{r:.3f}", int(t == pr)]
                     for p, t, pr, r in zip(paths, y, preds, ratios)]

    print("요약 (Leave-One-Painting-Out 정확도)")
    for mode, kind, acc in summary:
        print(f"  {mode:<6} {kind.upper():<4} {acc:.0%}")

    # 최종 모델: 패치 모드로 전체 데이터 학습 후 저장 (predict.py 가 사용)
    X = np.concatenate(feats["patch"])
    Y = np.concatenate([np.full(len(f), t) for f, t in zip(feats["patch"], y)])
    for kind in ("svm", "knn"):
        ArtClassifier(kind=kind, k=5).fit(X, Y).save(ROOT / "models")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "loocv_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "classifier", "file", "true", "pred", "forgery_ratio", "correct"])
        w.writerows(rows)
    print("\n결과 저장: results/loocv_results.csv, 모델 저장: models/ (패치 모드)")


if __name__ == "__main__":
    main()
