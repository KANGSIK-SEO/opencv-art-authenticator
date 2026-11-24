# OpenCV 그림 진품/위작 분류기

OpenCV로 그림의 색채·붓질 질감·선명도·균열(크라클뤼르) 특징을 뽑고,
`cv2.ml`의 SVM / KNN으로 **진품(Genuine) vs 위작(Forgery)** 을 분류하는 실험 프로젝트입니다.

## 데이터 (위키미디어 커먼스, 클래스당 5점)

| 클래스 | 화가 | 작품 |
|---|---|---|
| genuine | 요하네스 베르메르 (진품) | 우유 따르는 여인, 진주 귀걸이를 한 소녀, 회화의 기술, 레이스 뜨는 여인, 합주 |
| forgery | 한 판 메이헤런 (베르메르 위작) | 엠마오의 저녁식사, 시턴 켜는 여인, 악보 읽는 여인, 웃는 소녀, 레이스 뜨는 여인(위작) |

판 메이헤런은 1930~40년대 베르메르 위작으로 유명한 화가라, "같은 화풍을 노린 실제 위작" 데이터가 됩니다.
출처 URL과 라이선스(퍼블릭 도메인 8점, CC0 2점)는 `data/sources.json`에 있습니다.

## 실행

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python download_images.py      # (선택) 이미지를 다시 받기 — data/ 에 이미 들어 있음
python train.py                # 교차검증 + 모델 저장 (models/)
python predict.py 그림.jpg      # 새 그림 판정 (--model knn, --grid 4)
```

> OpenCV 5.x에서는 `cv2.ml`이 contrib로 옮겨져서 `opencv-python<5`로 고정했습니다.

## 구조

```
art_auth/features.py   OpenCV 특징 추출 (57차원)
art_auth/model.py      cv2.ml SVM/KNN 래퍼 (표준화·클래스 균형·저장/로드)
download_images.py     위키미디어 커먼스 API로 이미지 수집
train.py               Leave-One-Painting-Out 평가 (그림 통째 / 4x4 패치 다수결)
predict.py             학습된 모델로 판정
```

### 특징 (art_auth/features.py)
- **색채**: Lab 평균·표준편차, HSV 색상 히스토그램(12구간), 평균 채도
- **붓질 질감**: Gabor 필터(2스케일 × 4방향) 응답, LBP 히스토그램
- **선명도**: 라플라시안 분산, Sobel 그래디언트 통계
- **균열 근사**: Canny 엣지 밀도, 블랙햇 형태학 균열 밀도, FFT 고주파 에너지 비율

## 결과 (Leave-One-Painting-Out, 10점)

| 모드 | SVM | KNN |
|---|---|---|
| 그림 통째 (1 벡터/그림) | 40% | 30% |
| 4x4 패치 + 다수결 | 20% | 30% |

**솔직한 해석: 현재 데이터로는 우연(50%) 수준 이하입니다.**
- 10점은 57차원 특징을 학습하기엔 턱없이 적어서, 분류기가 "진품다움"이 아니라
  각 그림의 스캔 상태·색조·구도 같은 개별 특성을 외웁니다.
- 위키미디어 이미지는 스캔 장비·조명·JPEG 압축이 제각각이라, 이 차이가 화법 차이보다 큽니다.
- 학습에 쓴 그림을 `predict.py`로 다시 넣으면 잘 맞히지만, 그건 정답을 본 상태라 의미가 없습니다.

### 개선 방향
1. 데이터 확대 (클래스당 수십~수백 점, 예: WikiArt, 미술관 오픈액세스)
2. 같은 조건의 고해상도 촬영본 사용, 색 보정·해상도 정규화
3. 특징 선택/PCA로 차원 축소, 또는 사전학습 CNN 특징(ResNet 등) + 소규모 분류기

*교육·실험용 프로젝트이며 실제 감정에 쓸 수 없습니다.*
