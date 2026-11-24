"""cv2.ml 분류기(SVM / KNN) 래퍼 — 표준화(z-score)까지 포함해 저장/로드합니다."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

LABELS = {0: "genuine", 1: "forgery"}


class ArtClassifier:
    def __init__(self, kind: str = "svm", k: int = 3):
        self.kind = kind
        self.k = k
        self.mean = None
        self.std = None
        self.model = None

    def _norm(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype(np.float32)

    @staticmethod
    def _balance(X: np.ndarray, y: np.ndarray):
        """소수 클래스를 복제해 클래스 수를 맞춥니다.

        Leave-one-out 에서 한 점을 빼면 학습셋이 4:5 처럼 불균형해지고,
        분류기가 다수 클래스(= 빠진 그림의 반대 클래스)로 쏠려 정확도가
        우연(50%)보다 낮게 나오는 편향이 생깁니다. 이를 막기 위한 처리입니다.
        """
        classes, counts = np.unique(y, return_counts=True)
        n = counts.max()
        Xs, ys = [], []
        for c in classes:
            idx = np.where(y == c)[0]
            idx = np.resize(idx, n)  # 결정적(랜덤 없음) 순환 복제
            Xs.append(X[idx])
            ys.append(y[idx])
        return np.concatenate(Xs), np.concatenate(ys)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ArtClassifier":
        X, y = self._balance(X, y)
        self.mean = X.mean(0)
        self.std = X.std(0) + 1e-6
        Xn = self._norm(X)
        yi = y.astype(np.int32)
        if self.kind == "svm":
            m = cv2.ml.SVM_create()
            m.setType(cv2.ml.SVM_C_SVC)
            m.setKernel(cv2.ml.SVM_LINEAR)  # 표본이 적어 선형 커널이 과적합에 덜 민감
            m.setC(0.1)
            m.train(Xn, cv2.ml.ROW_SAMPLE, yi)
        elif self.kind == "knn":
            m = cv2.ml.KNearest_create()
            m.setDefaultK(self.k)
            m.train(Xn, cv2.ml.ROW_SAMPLE, yi)
        else:
            raise ValueError(f"알 수 없는 분류기: {self.kind}")
        self.model = m
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xn = self._norm(np.atleast_2d(X))
        if self.kind == "svm":
            _, out = self.model.predict(Xn)
        else:
            _, out, _, _ = self.model.findNearest(Xn, self.k)
        return out.ravel().astype(int)

    def score(self, X: np.ndarray) -> np.ndarray:
        """SVM: 원시 결정함수 값(OpenCV 부호 규약상 클래스별 부호가 다름). KNN: 이웃 중 위작 비율."""
        Xn = self._norm(np.atleast_2d(X))
        if self.kind == "svm":
            _, raw = self.model.predict(Xn, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
            return raw.ravel()
        _, _, neigh, _ = self.model.findNearest(Xn, self.k)
        return neigh.mean(1)

    def save(self, directory: str | Path):
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.model.save(str(d / f"{self.kind}.xml"))
        np.savez(d / f"{self.kind}_norm.npz", mean=self.mean, std=self.std)
        (d / f"{self.kind}_meta.json").write_text(json.dumps({"kind": self.kind, "k": self.k}))

    @classmethod
    def load(cls, directory: str | Path, kind: str = "svm") -> "ArtClassifier":
        d = Path(directory)
        meta = json.loads((d / f"{kind}_meta.json").read_text())
        obj = cls(kind=meta["kind"], k=meta["k"])
        norm = np.load(d / f"{kind}_norm.npz")
        obj.mean, obj.std = norm["mean"], norm["std"]
        if kind == "svm":
            obj.model = cv2.ml.SVM_load(str(d / "svm.xml"))
        else:
            obj.model = cv2.ml.KNearest_load(str(d / "knn.xml"))
        return obj
