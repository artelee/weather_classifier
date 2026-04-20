# 날씨 적응형 영상 전처리 파이프라인
## Weather-Adaptive Image Preprocessing Pipeline for Railroad Crossing CCTV

악천후(안개 / 비 / 눈) 환경에서 촬영된 CCTV 영상을 자동으로 판별하고,
날씨별 맞춤 전처리를 적용한 후 YOLO 검출 성능까지 비교할 수 있는 GUI 기반 파이프라인.

---

## 1. 환경 설정

```bash
pip install -r requirements.txt
```

포함되는 주요 패키지:
- `opencv-contrib-python` — 영상처리 전반
- `numpy`, `scipy` — 수치 계산 / 통계
- `Pillow` — Tkinter GUI 이미지 표시
- `ultralytics` — YOLO 검출 비교용

---

## 2. ACDC 데이터셋 구성

1. https://acdc.vision.ee.ethz.ch/ 에서 `rgb_anon` 다운로드
2. 아래 구조로 배치:

```
data/ACDC/rgb_anon_trainvaltest/
└── rgb_anon/
    ├── fog/   { train, val, test, train_ref, val_ref, test_ref }
    ├── rain/  { ... }
    ├── snow/  { ... }
    └── night/ { ... }
```

`*_ref` 폴더는 동일 장소의 맑은 날 대응 이미지 (PSNR / SSIM 평가용).

---

## 3. 프로젝트 구조

```
weather_classification/
├── main.py                 # 콘솔 일괄 처리
├── gui_app.py              # Tkinter GUI (권장)
├── weather_classifier.py   # 날씨 자동 분류기
├── pipeline_fog.py         # 안개 전처리
├── pipeline_rain.py        # 비 전처리
├── pipeline_snow.py        # 눈 전처리
├── evaluator.py            # 품질 지표 (에지 / 대비 / SNR / PSNR / SSIM)
├── visualizer.py           # 결과 시각화 & 저장
├── test_features.py        # 분류 특징 통계 & 정확도 측정
├── yolo_eval.py            # YOLO 검출 비교 (일괄)
└── requirements.txt
```

---

## 4. 실행 방법

### GUI (권장)
```bash
python gui_app.py
```

GUI 기능:
- **폴더 선택** / **파일 선택** — 단일·다중 이미지 로드
- **이전 / 다음** 또는 ← / → 키로 탐색
- **현재 결과 저장** — Before / After 이미지 저장
- **발표용 저장** — 한글 라벨 포함된 Before / After 합성 PNG 저장
- **전체 일괄 처리 / 저장** — 폴더 전체를 백그라운드 처리 후 `_processed/` 에 저장
- **단계별 시각화** — 현재 이미지의 파이프라인 중간 단계(마스크·Dark Channel 히트맵 등)를 그리드로 표시
- **YOLO 검출 비교** — YOLO 모델(`yolo26m.pt`)을 로드해 Before / After 양쪽에 바운딩 박스 + 검출 수·confidence 비교

### 콘솔 (ACDC 전체 일괄 처리)
```bash
python main.py
```

### 분류 특징 통계 확인
```bash
python test_features.py
```

---

## 5. 분류 알고리즘

입력 이미지에서 **15개 특징**을 추출한 뒤, 점수 기반 규칙으로 날씨를 결정.

### 추출 특징

| 분류 | 특징 | 설명 |
|---|---|---|
| 히스토그램 통계 | `brightness_mean`, `brightness_std`, `brightness_skew` | 밝기 평균 / 편차 / 왜도 |
| Dynamic range | `contrast` (p95 − p5) | 밝기 5~95 퍼센타일 폭 |
| 채도 통계 | `saturation`, `saturation_std`, `low_saturation_ratio` | HSV S 채널 평균 / 편차 / S<30 비율 |
| 주파수 | `hf_energy`, `directional_ratio` | 2D FFT 기반 고주파 에너지 / 방향별 비율 |
| 모폴로지 | `bright_blob_ratio`, `bright_blob_intensity` | Opening 전후 밝은 blob 변화량 |
| 쌓인 눈 | `snow_ground_ratio` | V > 200 & S < 30 픽셀 비율 |
| Dark Channel | `dark_channel_mean` | 패치별 RGB 최솟값의 평균 (DCP) |
| 에지 밀도 | `edge_density` | Sobel gradient > 30 픽셀 비율 |
| 지역 대비 분산 | `local_contrast_var` | 16×16 패치별 표준편차의 분산 |

### 분류 규칙 (점수 기반)

각 특징의 구간별로 후보 날씨에 점수를 가산하고 총점이 가장 높은 클래스를 선택.

| 지표 | 해석 |
|---|---|
| `contrast` 높음 (>195) | 비 유리 |
| `brightness_mean` 낮음 (<110) | 비 유리 |
| `saturation` 높음 (>30) | 비 유리 |
| `bright_blob_ratio` 높음 (>0.07) | 눈 유리 |
| `low_saturation_ratio` 매우 높음 (>0.85) | 눈 유리 |
| `snow_ground_ratio` 높음 (>0.15) | 눈 유리 |
| `dark_channel_mean` 높음 (>120) | 안개 유리 |
| `edge_density` 낮음 (<0.03) | 안개 유리 |
| `local_contrast_var` 작음 (<8) | 안개 유리 |

---

## 6. 날씨별 전처리 파이프라인

### 안개 제거 (FogRemovalPipeline)

1. **Dark Channel 시각화** — 안개 강도 히트맵 (JET 컬러맵)
2. **CLAHE** — HSV V 채널 적응형 히스토그램 균일화 (clipLimit 3.0, tile 8×8)
3. **감마 보정** (γ=1.3) — 뿌연 밝기 감쇠
4. **채도 강화** — S 채널 ×1.3 으로 색 복원
5. **언샤프 마스킹** — GaussianBlur(σ=2) 기반 에지 복원

### 비 제거 (RainRemovalPipeline)

1. **빗줄기 마스크 검출** — Sobel 수직 에지 + 국소 평균 대비 밝기 조건 + 모폴로지 closing/opening
2. **방향성 FFT 필터** — 중심 근처 수평축 밴드(폭 3행)의 고주파 영역을 가우시안 감쇠(×0.3)로 억제
3. **Median 필터** (ksize=5) — 잔여 줄무늬 제거
4. **CLAHE** (clipLimit 2.5)
5. **언샤프 마스킹**

### 눈 제거 (SnowRemovalPipeline)

1. **눈 입자 검출** — 밝기(국소 평균 +30) ∧ 저채도(S < 40) ∧ 고명도(V > 180) 조건 결합 → Opening + Connected-components 크기 필터 → Dilation
2. **Inpainting** — `cv2.INPAINT_TELEA` 로 눈 입자 영역 복원 (r=5)
3. **HSI 대비 강화** — S 채널 ×1.5 (20 초과만), V 채널 감마 보정 (γ=1.2)
4. **CLAHE** (clipLimit 2.5)
5. **언샤프 마스킹**

---

## 7. 평가 지표

[evaluator.py](evaluator.py) 에서 계산:

| 지표 | 설명 |
|---|---|
| Edge strength | Sobel gradient magnitude 평균 |
| Contrast | p95 − p5 동적 범위 |
| SNR | 평균 / 노이즈 표준편차 기반 |
| PSNR | 레퍼런스 이미지 대비 (있을 경우) |
| SSIM | 레퍼런스 이미지 대비 구조 유사도 (있을 경우) |

---

## 8. 출력물

```
output/
├── images/
│   ├── before/   # 원본 이미지
│   └── after/    # 전처리 이미지
├── comparisons/  # Before vs After vs GT 비교 PNG
├── yolo_comparison/  # YOLO 바운딩 박스 비교 (yolo_eval.py 실행 시)
└── summary/
    └── results_summary.txt
```

GUI에서 발표용 저장 / 일괄 저장 시에는 원본 폴더 하위에 `_processed/`, `_presentation/`, `_steps/` 등이 생성됩니다.

---

