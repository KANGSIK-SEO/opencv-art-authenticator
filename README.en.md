# OpenCV Painting Genuine/Forgery Classifier

An experimental project that extracts a painting's color, brushstroke texture, sharpness, and crack (craquelure) features using OpenCV,
and classifies **Genuine vs Forgery** using SVM / KNN from `cv2.ml`.

## Data (Wikimedia Commons, 5 pieces per class)

| Class | Painter | Works |
|---|---|---|
| genuine | Johannes Vermeer (genuine) | The Milkmaid, Girl with a Pearl Earring, The Art of Painting, The Lacemaker, The Concert |
| forgery | Han van Meegeren (Vermeer forger) | The Supper at Emmaus, Woman Playing a Lute, Woman Reading Music, The Laughing Girl, The Lacemaker (forgery) |

Van Meegeren is a painter famous for his 1930s–40s Vermeer forgeries, which makes this data "real forgeries aiming at the same style."
Source URLs and licenses (8 public domain pieces, 2 CC0 pieces) are in `data/sources.json`.

## Running

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python download_images.py      # (optional) re-download images — already included in data/
python train.py                # cross-validation + save model (models/)
python predict.py painting.jpg # classify a new painting (--model knn, --grid 4)
```

> In OpenCV 5.x, `cv2.ml` moved to contrib, so this project is pinned to `opencv-python<5`.

## Structure

```
art_auth/features.py   OpenCV feature extraction (57 dimensions)
art_auth/model.py      cv2.ml SVM/KNN wrapper (standardization, class balancing, save/load)
download_images.py     Collects images via the Wikimedia Commons API
train.py               Leave-One-Painting-Out evaluation (whole painting / 4x4 patch majority vote)
predict.py             Classify using the trained model
```

### Features (art_auth/features.py)
- **Color**: Lab mean/standard deviation, HSV color histogram (12 bins), mean saturation
- **Brushstroke texture**: Gabor filter responses (2 scales x 4 orientations), LBP histogram
- **Sharpness**: Laplacian variance, Sobel gradient statistics
- **Crack approximation**: Canny edge density, black-hat morphological crack density, FFT high-frequency energy ratio

## Results (Leave-One-Painting-Out, 10 pieces)

| Mode | SVM | KNN |
|---|---|---|
| Whole painting (1 vector/painting) | 40% | 30% |
| 4x4 patch + majority vote | 20% | 30% |

**Honest interpretation: with the current data, this is at or below chance level (50%).**
- 10 pieces is far too few to learn 57-dimensional features from, so the classifier ends up memorizing
  each painting's individual characteristics — such as scan condition, tone, and composition — rather than "genuineness."
- Wikimedia images vary widely in scanning equipment, lighting, and JPEG compression, and these differences are
  larger than the differences in painting style.
- If you feed the training paintings back into `predict.py`, it gets them right, but that's meaningless since it has already seen the answer.

### Directions for improvement
1. Expand the dataset (tens to hundreds of pieces per class, e.g. WikiArt, museum open-access collections)
2. Use high-resolution photographs taken under the same conditions, with color correction and resolution normalization
3. Reduce dimensionality via feature selection/PCA, or use pretrained CNN features (e.g. ResNet) with a small classifier

*This is an educational/experimental project and cannot be used for actual authentication.*
