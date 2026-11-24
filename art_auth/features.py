"""OpenCV 기반 그림 특징 추출.

진품/위작을 가르는 단서로 감정가들이 보는 것들을 단순한 수치로 근사합니다.
- 색채(팔레트): Lab 색공간 평균·표준편차, HSV 색상 히스토그램
- 붓질/질감: Gabor 필터 응답, LBP(Local Binary Pattern) 히스토그램
- 세부 묘사·선명도: 라플라시안 분산, Sobel 그래디언트 통계
- 균열(크라클뤼르) 근사: Canny 엣지 밀도, 블랙햇 균열 밀도, 고주파(FFT) 에너지 비율
"""
from __future__ import annotations

import cv2
import numpy as np

TARGET_SIDE = 512  # 해상도 차이를 줄이기 위해 긴 변을 이 크기로 맞춤


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {path}")
    h, w = img.shape[:2]
    scale = TARGET_SIDE / max(h, w)
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def color_features(img: np.ndarray) -> list[float]:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    feats = list(lab.mean(0) / 255) + list(lab.std(0) / 255)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).ravel()
    feats += list(hist / hist.sum())
    feats.append(float(hsv[..., 1].mean() / 255))  # 평균 채도
    return feats


def gabor_features(gray: np.ndarray) -> list[float]:
    feats = []
    g = gray.astype(np.float32) / 255
    for ksize, lambd in ((9, 6.0), (21, 12.0)):
        for theta in np.arange(0, np.pi, np.pi / 4):
            kern = cv2.getGaborKernel((ksize, ksize), ksize / 3, theta, lambd, 0.5, 0, ktype=cv2.CV_32F)
            resp = cv2.filter2D(g, cv2.CV_32F, kern)
            feats += [float(np.abs(resp).mean()), float(resp.std())]
    return feats


def lbp_histogram(gray: np.ndarray) -> list[float]:
    """8-이웃 LBP(반지름 1)를 numpy로 계산 후 16구간 히스토그램."""
    c = gray[1:-1, 1:-1].astype(np.int16)
    code = np.zeros_like(c, dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        nb = gray[1 + dy:gray.shape[0] - 1 + dy, 1 + dx:gray.shape[1] - 1 + dx].astype(np.int16)
        code |= ((nb >= c).astype(np.uint8) << bit)
    hist = cv2.calcHist([code], [0], None, [16], [0, 256]).ravel()
    return list(hist / hist.sum())


def sharpness_and_crack_features(gray: np.ndarray) -> list[float]:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    edges = cv2.Canny(gray, 50, 150)
    # 블랙햇: 밝은 물감층 사이의 가는 어두운 선(균열)을 강조
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    _, cracks = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    power = np.abs(f) ** 2
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2)
    high_ratio = power[r > min(h, w) / 4].sum() / power.sum()

    return [
        float(np.log1p(lap.var())),
        float(mag.mean() / 255), float(mag.std() / 255),
        float((edges > 0).mean()),
        float((cracks > 0).mean()),
        float(high_ratio * 100),
    ]


def extract_features(path: str) -> np.ndarray:
    img = load_image(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    feats = (
        color_features(img)
        + gabor_features(gray)
        + lbp_histogram(gray)
        + sharpness_and_crack_features(gray)
    )
    return np.asarray(feats, dtype=np.float32)


def _features_from_bgr(img: np.ndarray) -> list[float]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return color_features(img) + gabor_features(gray) + lbp_histogram(gray) + sharpness_and_crack_features(gray)


def extract_patch_features(path: str, grid: int = 4) -> np.ndarray:
    """그림을 grid x grid 패치로 나눠 패치마다 특징을 뽑습니다 → (grid*grid, d).

    붓질·균열 같은 질감 단서는 국소적이라 패치 단위가 잘 맞고,
    표본 수도 10점 → 160패치로 늘어나 분류기가 덜 흔들립니다.
    """
    img = load_image(path)
    h, w = img.shape[:2]
    ph, pw = h // grid, w // grid
    feats = []
    for r in range(grid):
        for c in range(grid):
            patch = img[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            feats.append(_features_from_bgr(patch))
    return np.asarray(feats, dtype=np.float32)
