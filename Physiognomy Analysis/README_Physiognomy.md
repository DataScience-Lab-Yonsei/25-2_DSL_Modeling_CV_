# 👁️‍🗨️ Physiognomy Analysis – 관상 자동 해석 프로그램

## 🧩 개요
이 프로젝트는 **MediaPipe FaceMesh**를 이용해 얼굴 랜드마크(478개)를 추출하고, 각 부위별 특징값(광대뼈, 턱, 눈, 코, 입, 눈썹)을 계산하여,  
**통계 기반 임계값(평균 + 표준편차 마진)**으로 관상적 라벨(예: "큰 눈", "짧은 턱", "광대뼈가 높다")을 자동 분류하는 프로그램입니다.  
최종적으로 **`관상백과_useful.csv`** 내의 해석 텍스트를 매칭하여, 한 사람의 얼굴 이미지로부터 자동 해설 CSV를 생성합니다.

---

## 🧱 디렉토리 구조

```
📁 physiognomy_project/
 ├── extract_features.py         # 얼굴 각 부위별 피처 계산 (핵심 로직)
 ├── face_features.py            # 통계 기반 분류 및 라벨링
 ├── physiognomy.py              # 통합 실행 파이프라인 (Gwansang 함수)
 ├── feature_stats/
 │    └── feature_thresholds.csv # 부위별 평균, 표준편차 통계
 ├── 관상백과_useful.csv          # 특징 라벨 → 해석 텍스트 매칭 테이블
 └── facemesh_out/               # 분석 결과(landmarks.csv, overlay.jpg, 해설.csv 등)
```

---

## ⚙️ 의존성

```bash
pip install mediapipe opencv-python numpy pandas
```

---

## 🧠 전체 파이프라인 요약

1. **얼굴 랜드마크 추출** – `extract_facemesh_landmarks()`
   - MediaPipe FaceMesh 모델을 사용해 얼굴의 478개 점 좌표 `(x, y, z_raw)` 추출  
   - 정규화 좌표([0,1])로 변환, 필요 시 디버그 이미지(`overlay.jpg`, `indexed.jpg`) 저장

2. **부위별 특징 계산** – `extract_features.py`
   - 각 부위별 특징값 계산 (Cheekbone, Chin, Mouth, Nose, Eye, Brow)
   - 거리비, 각도, 곡률, z-depth 등을 기준으로 지표화
   - 결과는 `@dataclass` 형태로 `.to_dict()` 변환 가능

3. **통계 기반 분류** – `face_features.py`
   - `feature_thresholds.csv` 내의 평균(`mu`), 표준편차(`sd`)를 참조  
   - `x > T + k*sd` → “크다”, `x < T - k*sd` → “작다”  
   - 중립 구간은 `neutral_policy`에 따라 skip/negative 처리
   - 성별별 통계(`mu_male`, `mu_female`) 자동 반영

4. **관상 해설 매칭** – `physiognomy.py`
   - 분류된 라벨을 `관상백과_useful.csv`와 비교
   - “특징” 컬럼을 기준으로 매칭된 해석을 추출
   - 결과 CSV (`facemesh_out/{이름}/{이름}의 관상.csv`) 생성

5. **최종 실행 함수** – `Gwansang(image_path)`
   - 위 모든 단계를 자동으로 실행
   - 결과: `labels, meta, matched_df`

---

## 🔍 주요 모듈 및 함수 설명

### 🧩 `extract_features.py`
피처 계산의 핵심 모듈. FaceMesh 결과(`landmarks: Dict[int, (x,y,z)]`)를 입력받아 각 부위별 지표를 계산합니다.

| 부위 | 주요 함수 | 주요 지표 |
|------|------------|------------|
| **광대뼈** | `cheekbone_feature()` | `cb_z`(돌출도), `cb_w`(폭 비율), `cb_h`(높낮이 비율) |
| **턱** | `chin_feature()` | `chin_length`, `chin_z`, `chin_w`, `wide_chin_roundness`, `narrow_chin_roundness` |
| **입/인중** | `mouth_feature()` | `philtrum_width`, `philtrum_depth`, `mouth_width`, `lip_thickness`, `mouth_corner_height` |
| **코** | `nose_feature()` | `nose_height_ratio`, `nose_length_norm`, `nose_width_mean`, `nose_tip_pitch_deg` |
| **눈** | `eye_feature()` | `area_over_face`, `hw_ratio`, `upper_curvature`, `angle_deg`, `sclera_gap` |
| **눈썹** | `brow_feature()` | `thickness`, `length`, `tail_angle`, `flatness`, `brow_distance`, `brow_eye_gap` |

모든 함수는 다음 형태로 사용 가능:
```python
from extract_features import extract_cheekbone_from_image, ZNormMode
feat = extract_cheekbone_from_image("face.jpg", z_norm_mode=ZNormMode.FACE_WIDTH_234_454)
print(feat.to_dict())
```

> ⚙️ 내부적으로 `_save_debug_outputs()`가 `overlay.jpg`, `indexed.jpg`, `landmarks.csv`를 저장하여 시각적 확인이 가능합니다.

---

### 🧩 `face_features.py`
부위별 수치들을 통계적 기준으로 분류하는 모듈.

#### 주요 함수
| 함수 | 설명 |
|------|------|
| `load_gendered_stats(csv_path, is_male)` | 통계 CSV를 읽어 성별별 평균, 표준편차 로드 |
| `classify_features_from_stats()` | eyes/brow/nose/mouth/chin/cheekbone dict를 받아 라벨 리스트 생성 |
| `classify_from_stats_csv()` | CSV 경로까지 포함한 통합 편의 함수 |

#### 라벨링 예시
```python
labels, meta = classify_from_stats_csv(sample, "feature_stats/feature_thresholds.csv", is_male=True)
print(labels)
# ["큰 눈", "굵은 눈썹", "높은 코", "짧은 턱", "광대뼈가 높다"]
```

- `k`: 표준편차 계수 (기본 0.5 → 중립대 확장/축소 가능)
- `neutral_policy`: `"skip"` or `"negative"`

---

### 🧩 `physiognomy.py`
최종 통합 실행 스크립트.

#### 주요 함수
| 함수 | 역할 |
|------|------|
| `extract_feats(image_path, ...)` | 이미지 1장을 입력받아 모든 부위 피처 계산 후 분류 라벨 반환 |
| `match_and_save(input_features, paths, output_path)` | 라벨을 해석 CSV(`관상백과_useful.csv`)와 매칭 |
| `Gwansang(image_path, ...)` | 최종 관상 분석 실행 (피처 추출 → 라벨 분류 → 해석 매칭 → CSV 저장) |

#### 사용 예시
```python
from physiognomy import Gwansang

labels, meta, df = Gwansang(
    image_path="sample_face.jpg",
    stats_csv_path="feature_stats/feature_thresholds.csv",
    is_male=True,
    save_debug=True
)

print(labels)
# ['큰 눈', '짧은 턱', '넓은 인중', '코끝이 올라간 사람', ...]

print(df.head())  # 특징별 해석 텍스트 포함
```

> 결과는 `facemesh_out/sample_face/sample_face의 관상.csv`에 저장됩니다.

---

## 📊 출력 예시

```
facemesh_out/
 └── sample_face/
      ├── landmarks.csv
      ├── overlay.jpg
      ├── indexed.jpg
      ├── sample_face의 관상.csv
```

`sample_face의 관상.csv` 예시:
| 부위 | 특징 | 해석 |
|------|------|------|
| 눈 | 큰 눈 | 감정 표현이 풍부하고 정서적이다. |
| 코 | 높은 코 | 자존감과 추진력이 강하다. |
| 턱 | 짧은 턱 | 감정적이지만 결단력이 빠르다. |

---

## 🧩 개발 노트
- **주요 모델:** MediaPipe BlazeFace + FaceMesh 3D Landmark Network  
- **정규화 기준:** `ZNormMode.FACE_WIDTH_234_454` (얼굴 폭 기반 z-depth 보정)  
- **디버깅 출력:** 랜드마크 좌표, 오버레이 이미지, CSV 자동 저장  
- **확장성:** 새로운 부위 추가 시 extract_features.py에 함수 추가 → face_features.py에 threshold 항목 추가만으로 확장 가능

---

## 🪄 요약
이 프로그램은 다음 단계를 수행합니다:

> 이미지 입력 → FaceMesh 랜드마크 추출 → 부위별 피처 계산 → 통계 기반 라벨 분류 → 해석 텍스트 매칭 → CSV 출력
