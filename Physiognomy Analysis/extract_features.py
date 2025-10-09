from __future__ import annotations
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Dict, Tuple, Optional
import math
import cv2
import numpy as np
import os
import csv

try:
    import mediapipe as mp
except ImportError as e:
    mp = None  # 라이브러리 모드: 상위 레이어에서 설치/주입 관리

# --- Types ---
# MediaPipe FaceMesh 인덱스 -> (x, y, z_raw)
Landmarks = Dict[int, Tuple[float, float, float]]

class ZNormMode(Enum):
    """z(깊이) 보정 스케일 옵션"""
    NONE = "none"                    # 정규화 안함(단일 이미지 내 상대 비교용)
    FACE_WIDTH_234_454 = "fw_234_454"  # dist(234,454)
    EYE_OUTER_33_263 = "eye_33_263"    # dist(33,263)

def _save_debug_outputs(image_bgr, landmarks: Landmarks, image_path: str, out_root: str = "facemesh_out"):
    """facemesh 분석 결과 저장 (landmarks.csv, overlay.jpg, indexed.jpg)."""
    base = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = os.path.join(out_root, base)
    os.makedirs(out_dir, exist_ok=True)

    # --- CSV 저장 ---
    csv_path = os.path.join(out_dir, "landmarks.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "x", "y", "z"])
        for i, (x, y, z) in landmarks.items():
            writer.writerow([i, x, y, z])

    # --- Overlay 이미지 저장 (점만 찍음) ---
    overlay = image_bgr.copy()
    h, w = overlay.shape[:2]
    for (x, y, _) in landmarks.values():
        cx, cy = int(x * w), int(y * h)
        cv2.circle(overlay, (cx, cy), 1, (0, 255, 0), -1)
    cv2.imwrite(os.path.join(out_dir, "overlay.jpg"), overlay)

    # --- Indexed 이미지 저장 (점 + 인덱스 번호) ---
    indexed = image_bgr.copy()
    for idx, (x, y, _) in landmarks.items():
        cx, cy = int(x * w), int(y * h)
        cv2.circle(indexed, (cx, cy), 1, (0, 0, 255), -1)
        cv2.putText(indexed, str(idx), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
    cv2.imwrite(os.path.join(out_dir, "indexed.jpg"), indexed)

# --- Geometry utils ---
def _dist_xy(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))

def _safe_div(a: float, b: float, eps: float = 1e-8) -> float:
    return float(a / b) if abs(b) > eps else 0.0

# --- MediaPipe wrapper ---
def extract_facemesh_landmarks(image_bgr: np.ndarray) -> Landmarks:
    """
    정규화 좌표계([0,1])로 (x, y, z_raw) 반환.
    z_raw는 MediaPipe의 '상대 깊이' 값(카메라/스케일 영향 받음).
    """
    if mp is None:
        raise RuntimeError("mediapipe가 설치되어 있지 않습니다. `pip install mediapipe` 후 사용하세요.")

    h, w = image_bgr.shape[:2]
    mp_face_mesh = mp.solutions.face_mesh

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(image_rgb)

    if not result.multi_face_landmarks:
        raise RuntimeError("얼굴을 감지하지 못했습니다.")

    lms = result.multi_face_landmarks[0].landmark
    return {i: (lms[i].x, lms[i].y, lms[i].z) for i in range(len(lms))}

# --- z 정규화 스케일러 ---
def _compute_z_scale(landmarks: Landmarks, mode: ZNormMode) -> float:
    def xy(i: int) -> Tuple[float, float]:
        x, y, _ = landmarks[i]
        return x, y

    if mode == ZNormMode.NONE:
        return 1.0
    elif mode == ZNormMode.FACE_WIDTH_234_454:
        return _dist_xy(xy(234), xy(454))
    elif mode == ZNormMode.EYE_OUTER_33_263:
        return _dist_xy(xy(33), xy(263))
    else:
        return 1.0

def _z_norm(z_raw: float, scale: float) -> float:
    return _safe_div(z_raw, scale)

@dataclass(frozen=True)
class CheekboneFeatures:
    cb_z: float  # 광대 돌출 정도
    cb_w: float  # 광대 넓이 (스케일 불변)
    cb_h: float  # 광대 높낮이 (세로 스케일 반영)
    z_norm_mode: ZNormMode

    def to_dict(self) -> dict:
        d = asdict(self)
        d["z_norm_mode"] = self.z_norm_mode.value
        return d

#################### 광대뼈 ####################
def cheekbone_feature(
    landmarks: Landmarks,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454
) -> CheekboneFeatures:
    """
    입력: MediaPipe FaceMesh 인덱스 기반 {(idx): (x, y, z_raw)} (x,y는 [0,1] 정규화 좌표)
    출력: CheekboneFeatures(cb_z, cb_w, cb_h)
    정의(사용자 제공 수식 그대로):
      cb_z = avg(
                z(50) - mean(z(N_left)),
                z(280) - mean(z(N_right))
             ),  z는 선택 모드로 정규화
      cb_w = dist(50,280) / dist(234,454)
      cb_h = ((dist(33,50) + dist(263,280))/2) * dist(10,152)
    """
    ### 헬퍼 함수들###
    def xy(i: int) -> Tuple[float, float]:
        x, y, _ = landmarks[i]
        return x, y

    def z_raw(i: int) -> float:
        return landmarks[i][2]

    # z 정규화 스케일
    z_scale = _compute_z_scale(landmarks, z_norm_mode)

    def z(i: int) -> float:
        return _z_norm(z_raw(i), z_scale)
    ################

    # cb_z : 광대 돌출 정도
    left_neighbors = [101, 117, 118, 123, 187, 205]
    right_neighbors = [330, 346, 347, 352, 411, 425]

    left_mean = float(np.mean([z(i) for i in left_neighbors]))
    right_mean = float(np.mean([z(i) for i in right_neighbors]))

    left_proj = z(50) - left_mean
    right_proj = z(280) - right_mean
    cb_z = float((left_proj + right_proj) / 2.0)

    # cb_w : 광대 좌우 폭
    cb_w = _safe_div(_dist_xy(xy(50), xy(280)), _dist_xy(xy(234), xy(454)))

    # cb_h : 광대 높낮이
    d1 = _dist_xy(xy(33), xy(50))
    d2 = _dist_xy(xy(263), xy(280))
    vertical_scale = _dist_xy(xy(10), xy(152))
    cb_h = _safe_div(np.mean([d1, d2]), vertical_scale) 

    return CheekboneFeatures(cb_z=cb_z, cb_w=cb_w, cb_h=cb_h, z_norm_mode=z_norm_mode)

# --- Public API: image/landmarks entry points ---
def extract_cheekbone_from_image(
    image_path: str,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454,
    save_debug: bool = False,
) -> CheekboneFeatures:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {image_path}")
    lms = extract_facemesh_landmarks(img)

    # 디버깅용 저장
    if save_debug:
        _save_debug_outputs(img, lms, image_path)

    return cheekbone_feature(lms, z_norm_mode=z_norm_mode)

def extract_cheekbone_from_landmarks( 
    landmarks: Landmarks, 
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454 
) -> CheekboneFeatures: 
    return cheekbone_feature(landmarks, z_norm_mode=z_norm_mode)
#################### 광대뼈 ####################

#################### 턱 ####################
@dataclass(frozen=True)
class ChinFeatures:
    chin_length: float     # 턱 길이(dist(17,152)/dist(10,152))
    chin_z: float          # 턱 돌출/후퇴(z(175)-z(18), z는 정규화 옵션 적용)
    chin_w: float          # 턱 폭(dist(136,365)/dist(234,454))
    wide_chin_roundness: float   # 넓은 턱 각도 평균
    narrow_chin_roundness: float  # 좁은 턱 각도 평균
    z_norm_mode: ZNormMode

    def to_dict(self) -> dict:
        d = asdict(self)
        d["z_norm_mode"] = self.z_norm_mode.value
        return d


def chin_feature(
    landmarks: Landmarks,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454,
) -> ChinFeatures:
    """
    입력: MediaPipe FaceMesh 인덱스 기반 {(idx): (x, y, z_raw)}
    출력: ChinFeatures(chin_length, chin_z, chin_w, chin_sharpness, z_norm_mode)

    정의:
      - chin_length = dist(17,152)/dist(10,152)
      - chin_z      = z(175) - z(18)           (z는 z_norm_mode로 정규화)
      - chin_w      = dist(136,365)/dist(234,454)
      - chin_sharpness:
          if chin_w > width_threshold:
              mean( angle(172-58-132), angle(397-288-361) )
          else:
              mean( angle(58-150-152), angle(288-379-152) )
      각도는 degree 단위.
    """
    

    def xy(i: int) -> Tuple[float, float]:
        x, y, _ = landmarks[i]
        return x, y

    def z_raw(i: int) -> float:
        return landmarks[i][2]

    # z 정규화 스케일
    z_scale = _compute_z_scale(landmarks, z_norm_mode)

    def z(i: int) -> float:
        return _z_norm(z_raw(i), z_scale)

    def dist(i: int, j: int) -> float:
        return _dist_xy(xy(i), xy(j))

    def angle_at(a: int, b: int, c: int) -> float:
        """
        점 b를 꼭짓점으로 하는 ∠ABC (벡터 BA, BC) 각도(degree).
        """
        bx, by = xy(b)
        ax, ay = xy(a)
        cx, cy = xy(c)
        v1 = np.array([ax - bx, ay - by], dtype=np.float64)
        v2 = np.array([cx - bx, cy - by], dtype=np.float64)
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-12 or n2 < 1e-12:
            return float("nan")
        cosang = float(np.dot(v1, v2) / (n1 * n2))
        cosang = max(-1.0, min(1.0, cosang))  # 수치 안정화
        return math.degrees(math.acos(cosang))

    # 1) 턱 길이
    chin_length = _safe_div(dist(17, 152), dist(10, 152))

    # 2) 턱 z (돌출/후퇴)
    chin_z = z(175) - z(18)

    # 3) 턱 폭
    chin_w = _safe_div(dist(136, 365), dist(234, 454))

    # 4) 턱 각도(세트 선택)
    # 넓은 턱 각 후보: 172을 꼭짓점으로 한 132-172-150, 397을 꼭짓점으로 한 361-397-379
    wide_angles = []
    wide_angles.append(angle_at(132, 172, 150))
    wide_angles.append(angle_at(361, 397, 379))
    wide_mean = float(np.nanmean(wide_angles)) if len(wide_angles) else float("nan")

    # 좁은 턱 각 후보: 150을 꼭짓점으로 한 58-150-152, 379을 꼭짓점으로 한 288-379-152
    narrow_angles = []
    narrow_angles.append(angle_at(58, 150, 152))
    narrow_angles.append(angle_at(288, 379, 152))
    narrow_mean = float(np.nanmean(narrow_angles)) if len(narrow_angles) else float("nan")

    wide_chin_roundness = wide_mean
    narrow_chin_roundness = narrow_mean

    return ChinFeatures(
        chin_length=chin_length,
        chin_z=chin_z,
        chin_w=chin_w,
        wide_chin_roundness=wide_chin_roundness,
        narrow_chin_roundness=narrow_chin_roundness,
        z_norm_mode=z_norm_mode
    )


def extract_chin_from_image(
    image_path: str,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454,
    save_debug: bool = False,
) -> ChinFeatures:
    """
    이미지 경로를 받아 턱 특징을 추출하는 편의 함수.
    디버그 저장(save_debug)은 기존 facemesh 저장 로직 재사용.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {image_path}")
    lms = extract_facemesh_landmarks(img)

    if save_debug:
        _save_debug_outputs(img, lms, image_path)

    return chin_feature(lms, z_norm_mode=z_norm_mode)


def extract_chin_from_landmarks(
    landmarks: Landmarks,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454,
) -> ChinFeatures:
    """이미 구한 랜드마크로부터 턱 특징만 추출."""
    return chin_feature(landmarks, z_norm_mode=z_norm_mode)
#################### 턱 ####################

#################### 입과 인중 ####################
@dataclass(frozen=True)
class MouthFeatures:
    philtrum_width: float         # 인중 너비
    philtrum_depth: float         # 인중 깊이 (작을수록 '골이 깊다'로 해석 가능)
    mouth_width: float            # 입 너비 (얼굴폭으로 정규화)
    upper_lip_thickness: float    # 윗입술 두께
    lower_lip_thickness: float    # 아랫입술 두께
    mouth_corner_height: float      # 입꼬리 높낮이
    z_norm_mode: ZNormMode

    def to_dict(self) -> dict:
        d = asdict(self)
        d["z_norm_mode"] = self.z_norm_mode.value
        return d


def mouth_feature(
    landmarks: Landmarks,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454
) -> MouthFeatures:
    """
    입력: MediaPipe FaceMesh 인덱스 기반 {(idx): (x, y, z_raw)}  (x,y는 [0,1] 정규화)
    출력: MouthFeatures( philtrum_width, philtrum_depth, mouth_width,
                         upper_lip_thickness, lower_lip_thickness, z_norm_mode )

    기준(분류는 추후 TH로 face_classify.py에서 수행):
      - 인중 너비(넓/좁): mean(dist(97,326), dist(167,393), dist(37,267))
      - 인중 깊이(깊/얕): mean(z(2), z(164), z(0))          # z는 선택 모드로 정규화
      - 입 크기(큰/작은 입): dist(61,291) / dist(234,454)
      - 입술 두께(얇/두꺼움):
          * 윗입술: mean(dist(37,82), dist(267,312))
          * 아랫입술: mean(dist(84,87), dist(14,17), dist(317,314))
      - 윗/아랫 입술 비교: ratio = upper / lower (분류 단계에서 활용)
      - 입가 들림/내림: mouth_corner_norm = mean(dist(468,61)+dist(473,291)) / 2 / dist(10,152)
    """
    def xy(i: int) -> Tuple[float, float]:
        x, y, _ = landmarks[i]
        return x, y

    def z_raw(i: int) -> float:
        return landmarks[i][2]

    # z 정규화 스케일
    z_scale = _compute_z_scale(landmarks, z_norm_mode)

    def z(i: int) -> float:
        return _z_norm(z_raw(i), z_scale)

    def dist(i: int, j: int) -> float:
        return _dist_xy(xy(i), xy(j))

    # --- 인중 너비 ---
    philtrum_width = float(np.mean([
        dist(97, 326),
        dist(167, 393),
        dist(37, 267),
    ]))

    # --- 인중 깊이 (z 평균) ---
    # 주의: 값이 작을수록 '골이 깊다'로 해석될 수 있음(카메라/정규화 부호체계에 따라 확인 권장)
    philtrum_depth = float(np.mean([
        z(2), z(164), z(0)
    ]))

    # --- 입 넓이 (얼굴 폭 정규화) ---
    mouth_width = _safe_div(dist(61, 291), dist(234, 454))

    # --- 입술 두께 ---
    upper_lip_thickness = float(np.mean([
        dist(37, 82),
        dist(267, 312)
    ]))

    lower_lip_thickness = float(np.mean([
        dist(87, 84),
        dist(14, 17),
        dist(317, 314)
    ]))

    def angle_3pts(corner, upper, lower):
        v1 = (upper[0] - corner[0], upper[1] - corner[1])
        v2 = (lower[0] - corner[0], lower[1] - corner[1])
        dot = v1[0]*v2[0] + v1[1]*v2[1]
        det = v1[0]*v2[1] - v1[1]*v2[0]
        return math.degrees(math.atan2(det, dot))

    # — 입꼬리 각도 —
    left_mouth_corner_angle = abs(angle_3pts(xy(61), xy(146), xy(91)))
    right_mouth_corner_angle = abs(angle_3pts(xy(291), xy(375), xy(321)))
    mouth_corner_height = float((left_mouth_corner_angle + right_mouth_corner_angle) / 2.0)

    return MouthFeatures(
        philtrum_width=philtrum_width,
        philtrum_depth=philtrum_depth,
        mouth_width=mouth_width,
        upper_lip_thickness=upper_lip_thickness,
        lower_lip_thickness=lower_lip_thickness,
        mouth_corner_height=mouth_corner_height,
        z_norm_mode=z_norm_mode
    )
def extract_mouth_from_image(
    image_path: str,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454,
    save_debug: bool = False,
) -> MouthFeatures:
    """
    이미지 경로를 받아 입과 인중 특징을 추출하는 편의 함수.
    디버그 저장(save_debug)은 기존 facemesh 저장 로직 재사용.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {image_path}")
    lms = extract_facemesh_landmarks(img)

    if save_debug:
        _save_debug_outputs(img, lms, image_path)

    return mouth_feature(lms, z_norm_mode=z_norm_mode)

def extract_mouth_from_landmarks(
    landmarks: Landmarks,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454
) -> MouthFeatures:
    """이미 구한 랜드마크로부터 입과 인중 특징만 추출."""
    return mouth_feature(landmarks, z_norm_mode=z_norm_mode)
#################### 입과인중 ####################

#################### 코 ####################
@dataclass(frozen=True)
class NoseFeatures:
    nose_height_ratio: float       # 높은/낮은 코 지표: z(4)/z(168)
    nose_length_norm: float        # 긴/짧은 코 지표: dist(168,1)/dist(10,152)
    nose_width_mean: float         # 폭이 넓/좁 지표: mean(dist(... 6쌍))
    alar_size_ratio: float         # 콧방울 크기 지표: mean(dist(48,220), dist(440,278)) / dist(137,366)
    nostril_openness_norm: float   # 콧구멍 넓이 지표: mean(좌,우)/dist(234,454)
    nose_tip_pitch_deg: float      # 코끝 들림/내림 각도(도)
    z_norm_mode: ZNormMode

    def to_dict(self) -> dict:
        d = asdict(self)
        d["z_norm_mode"] = self.z_norm_mode.value
        return d


def nose_feature(
    landmarks: Landmarks,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454
) -> NoseFeatures:
    """
    반환 특징:
      - nose_height_ratio      = z(4) / z(168)             # 높은/낮은 코 (z는 정규화 적용)
      - nose_length_norm       = dist(168,1) / dist(10,152)# 긴/짧은 코
      - nose_width_mean        = mean(                      # 폭 넓/좁
                                      dist(193,417), dist(122,351),
                                      dist(196,419), dist(3,248),
                                      dist(51,281),  dist(45,275)
                                    )
      - alar_size_ratio        = dist(48,278) / dist(234,454)
      - nostril_openness_norm  = ((dist(166,238) + dist(458,392))/2) / dist(234,454)
      - nose_tip_pitch_deg     = atan2 기반 코끝 pitch 각도(도)  # 들림: +, 내려감: −
    """

    def xy(i: int) -> Tuple[float, float]:
        x, y, _ = landmarks[i]
        return x, y

    def z_raw(i: int) -> float:
        return landmarks[i][2]

    # z 정규화 스케일
    z_scale = _compute_z_scale(landmarks, z_norm_mode)
    new_scale = abs(z_scale) + 1e-8

    def z(i: int) -> float:
        return _z_norm(z_raw(i), z_scale)

    def dist(i: int, j: int) -> float:
        return _dist_xy(xy(i), xy(j))

    z0 = float(np.mean([z_raw(234), z_raw(454), z_raw(10), z_raw(152)]))

    def z_local(i: int) -> float:
        # (z - z0) / |scale|
        return (z_raw(i) - z0) / new_scale

    # 1) 높은/낮은 코: z 비율 코끝-윗인중
    nose_height_ratio = z_local(2) - z_local(4)

    # 2) 긴/짧은 코: 길이 정규화
    nose_length_norm = _safe_div(dist(168, 1), dist(10, 152))

    # 3) 폭 넓/좁: 6쌍 평균
    nose_width_mean = _safe_div(float(np.mean([
        dist(193, 417), dist(122, 351),
        dist(196, 419), dist(3,   248),
        dist(51,  281), dist(45,  275),
    ])), dist(234, 454))

    # 4) 콧방울 크기: 콧방울 넓이 / 기준 거리
    alar_size_ratio = _safe_div(dist(48, 278), dist(234, 454))

    # 5) 콧구멍 넓이: 좌/우 콧구멍 폭 평균 / 얼굴 폭
    nostril_openness_norm = _safe_div(
        np.mean((dist(166, 238), dist(458, 392))),
        dist(234, 454)
    )

    # 6) 코끝 들림/내림 각도(도)
    #  - z는 "가까울수록 더 작음(더 음수)" 특성 → 들림을 + 로 보기 위해 -Δz 사용
    #  - dy는 위로 +가 되도록 (y_anchor - y_tip) 사용
    #  - y 스케일 보정: k = face_width / face_height
    tip, anchor = 4, 2
    face_h = dist(10, 152)
    k = _safe_div(dist(234, 454), face_h if face_h > 1e-8 else 1.0)

    _, y_tip  = xy(tip)
    _, y_anc  = xy(anchor)
    dz = z(anchor) - z(tip)           # 코끝이 더 앞으로(가까울수록) dz<0
    dy = (y_anc - y_tip) * k          # 위쪽이 +가 되도록

    theta = math.atan2(dz, abs(dy)) * (1 if dy >= 0 else -1)  # 라디안
    nose_tip_pitch_deg = math.degrees(theta)                   # 들림 + / 내려감 −

    return NoseFeatures(
        nose_height_ratio=nose_height_ratio,
        nose_length_norm=nose_length_norm,
        nose_width_mean=nose_width_mean,
        alar_size_ratio=alar_size_ratio,
        nostril_openness_norm=nostril_openness_norm,
        nose_tip_pitch_deg=nose_tip_pitch_deg,
        z_norm_mode=z_norm_mode
    )

def extract_nose_from_image(
    image_path: str,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454,
    save_debug: bool = False,
) -> NoseFeatures:
    """
    이미지 경로를 받아 코 특징을 추출하는 편의 함수.
    디버그 저장(save_debug)은 기존 facemesh 저장 로직 재사용.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {image_path}")
    lms = extract_facemesh_landmarks(img)

    if save_debug:
        _save_debug_outputs(img, lms, image_path)

    return nose_feature(lms, z_norm_mode=z_norm_mode)

def extract_nose_from_landmarks(
    landmarks: Landmarks,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454
) -> NoseFeatures:
    """이미 구한 랜드마크로부터 코 특징만 추출."""
    return nose_feature(landmarks, z_norm_mode=z_norm_mode)
#################### 코 ####################

#################### 눈 ####################
@dataclass(frozen=True)
class EyeFeatures:
    # 면적/얼굴면적
    left_area_over_face: float
    right_area_over_face: float

    # 세로/가로 비율 (높이/너비)
    left_hw_ratio: float
    right_hw_ratio: float

    # 상안검 곡률 (2차항 계수 절댓값)
    left_upper_curvature: float
    right_upper_curvature: float

    # 눈꼬리 기울기 각도(도)
    left_angle_deg: float
    right_angle_deg: float

    # 흰자 노출 (상/하) - 얼굴 높이 대비 비율
    sclera_upper_L: float
    sclera_lower_L: float
    sclera_upper_R: float
    sclera_lower_R: float

    # 양눈 사이/얼굴폭
    interocular_over_facew: float

    # 좌우 눈 면적 비대칭 비율
    area_asymmetry_ratio: float
    z_norm_mode: "ZNormMode"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["z_norm_mode"] = self.z_norm_mode.value
        return d


def eye_feature(
    landmarks: Landmarks,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454
) -> EyeFeatures:
    """
    입력: MediaPipe FaceMesh 인덱스 기반 {(idx): (x, y, z_raw)}
    출력: ChinFeatures(chin_length, chin_z, chin_w, chin_sharpness, z_norm_mode)

    - 큰/작은눈: eye_area / face_area
    - 둥근/가는눈: (height/width) + 상안검 곡률(abs 2차항)
    - 올라간/내려간 눈: 눈꼬리-눈앞머리 atan2 각도
    - 삼백안/사백안: (iris_top - upper_lid), (lower_lid - iris_bottom) / face_height
    - 양눈 사이: dist(133,362) / face_width
    - 좌우 차이: |area_L - area_R| / mean(area_L, area_R)
    """
    def xy(i: int) -> Tuple[float, float]:
        x, y, _ = landmarks[i]
        return x, y

    def dist_xy(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        ax, ay = a; bx, by = b
        return math.hypot(ax - bx, ay - by)

    def safe_div(a: float, b: float, eps: float = 1e-9) -> float:
        return a / b if abs(b) > eps else float("nan")

    def poly_area_xy(indices) -> float:
        pts = [xy(i) for i in indices]
        # shoelace
        x = [p[0] for p in pts]; y = [p[1] for p in pts]
        s1 = sum(x[i] * y[(i+1) % len(pts)] for i in range(len(pts)))
        s2 = sum(y[i] * x[(i+1) % len(pts)] for i in range(len(pts)))
        return abs(s1 - s2) * 0.5

    def quadratic_curvature(indices) -> float:
        pts = [xy(i) for i in indices]
        if len(pts) < 3:
            return float("nan")
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        try:
            coef = np.polyfit(xs, ys, deg=2)  # ys ≈ a x^2 + b x + c
            return abs(coef[0])
        except Exception:
            return float("nan")

    def z_raw(i: int) -> float:
        return landmarks[i][2]

    # z 정규화 스케일
    z_scale = _compute_z_scale(landmarks, z_norm_mode)

    def z(i: int) -> float:
        return _z_norm(z_raw(i), z_scale)



    # -------- 얼굴 스케일(정규화 기준) --------
    face_width  = dist_xy(xy(234), xy(454))
    face_height = dist_xy(xy(10),  xy(152))
    face_area_est = face_width * face_height

    # -------- 눈 윤곽(폴리곤) 인덱스 --------
    EYE_L = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
    EYE_R = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

    # -------- 눈 가로/세로 측정 인덱스 --------
    # 왼: 가로 33-133, 세로 159-145 / 오른: 가로 263-362, 세로 386-374
    left_w  = dist_xy(xy(33),  xy(133))
    left_h  = dist_xy(xy(159), xy(145))
    right_w = dist_xy(xy(263), xy(362))
    right_h = dist_xy(xy(386), xy(374))

    left_hw_ratio  = safe_div(left_h,  left_w)
    right_hw_ratio = safe_div(right_h, right_w)

    # -------- 면적/얼굴면적 --------
    area_L = poly_area_xy(EYE_L)
    area_R = poly_area_xy(EYE_R)
    left_area_over_face  = safe_div(area_L, face_area_est)
    right_area_over_face = safe_div(area_R, face_area_est)

    # -------- 상안검 곡률(2차항 계수 절댓값) --------
    # 왼쪽 상안검: 159,158,157,173,133  / 오른쪽 상안검: 386,385,384,398,362
    left_upper_curv  = quadratic_curvature([33, 246, 161, 160, 159, 158, 157, 173, 133])
    right_upper_curv = quadratic_curvature([263, 466, 388, 387, 386, 385, 384, 398, 362])

    # -------- 눈꼬리 각도(atan2) --------
    # 왼: outer=33, inner=133 / 오: outer=263, inner=362
    def eye_angle_deg(outer_idx: int, inner_idx: int) -> float:
        ox, oy = xy(outer_idx); ix, iy = xy(inner_idx)
        return math.degrees(math.atan2(iy - oy, ix - ox))
    left_angle_deg  = eye_angle_deg(33, 133)
    right_angle_deg = eye_angle_deg(263, 362)

    # -------- 홍채 vs 눈꺼풀 (흰자 노출) --------
    # 사용자가 쓰신 기준에 맞춰 iris top/bottom 인덱스를 아래로 설정
    # L: iris_top=470, iris_bottom=472, upper_lid=159, lower_lid=145
    # R: iris_top=475, iris_bottom=477, upper_lid=386, lower_lid=374
    def has_iris_LR() -> bool:
        return all(i in landmarks for i in (470,472,475,477))

    if has_iris_LR():
        iris_top_L, iris_bot_L = xy(470)[1], xy(472)[1]
        iris_top_R, iris_bot_R = xy(475)[1], xy(477)[1]
    else:
        # fallback: 상/하 안검의 중간값으로 근사
        iris_top_L = (xy(159)[1] + xy(159)[1]) * 0.5
        iris_bot_L = (xy(145)[1] + xy(145)[1]) * 0.5
        iris_top_R = (xy(386)[1] + xy(386)[1]) * 0.5
        iris_bot_R = (xy(374)[1] + xy(374)[1]) * 0.5

    upper_lid_L, lower_lid_L = xy(159)[1], xy(145)[1]
    upper_lid_R, lower_lid_R = xy(386)[1], xy(374)[1]

    # 얼굴 높이로 정규화
    sclera_upper_L = safe_div(iris_top_L  - upper_lid_L,  face_height)
    sclera_lower_L = safe_div(lower_lid_L - iris_bot_L,   face_height)
    sclera_upper_R = safe_div(iris_top_R  - upper_lid_R,  face_height)
    sclera_lower_R = safe_div(lower_lid_R - iris_bot_R,   face_height)

    # -------- 양눈 사이/얼굴폭 --------
    interocular = dist_xy(xy(133), xy(362))
    interocular_over_facew = safe_div(interocular, face_width)

    # -------- 좌우 면적 비대칭 --------
    mean_area = (area_L + area_R) * 0.5
    area_asymmetry_ratio = safe_div(abs(area_L - area_R), mean_area)

    return EyeFeatures(
        left_area_over_face=left_area_over_face,
        right_area_over_face=right_area_over_face,
        left_hw_ratio=left_hw_ratio,
        right_hw_ratio=right_hw_ratio,
        left_upper_curvature=left_upper_curv,
        right_upper_curvature=right_upper_curv,
        left_angle_deg=left_angle_deg,
        right_angle_deg=right_angle_deg,
        sclera_upper_L=sclera_upper_L,
        sclera_lower_L=sclera_lower_L,
        sclera_upper_R=sclera_upper_R,
        sclera_lower_R=sclera_lower_R,
        interocular_over_facew=interocular_over_facew,
        area_asymmetry_ratio=area_asymmetry_ratio,
        z_norm_mode=z_norm_mode if z_norm_mode is not None else ZNormMode.FACE_WIDTH_234_454
    )


def extract_eye_from_image(
    image_path: str,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454,
    save_debug: bool = False,
) -> EyeFeatures:
    """
    이미지 경로를 받아 눈 특징을 추출하는 편의 함수.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {image_path}")
    lms = extract_facemesh_landmarks(img)

    if save_debug:
        _save_debug_outputs(img, lms, image_path)

    return eye_feature(lms, z_norm_mode=z_norm_mode)


def extract_eye_from_landmarks(
    landmarks: Landmarks,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454
) -> EyeFeatures:
    """이미 구한 랜드마크로부터 눈 특징만 추출."""
    return eye_feature(landmarks, z_norm_mode=z_norm_mode)
#################### 눈 ####################

#################### 눈썹 ####################
@dataclass(frozen=True)
class BrowFeatures:
    left_brow_thickness: float
    right_brow_thickness: float

    left_brow_length: float
    right_brow_length: float

    left_brow_tail_angle: float
    right_brow_tail_angle: float

    left_brow_flatness: float
    right_brow_flatness: float

    brow_distance: float
    brow_eye_gap_L: float
    brow_eye_gap_R: float

    z_norm_mode: "ZNormMode"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["z_norm_mode"] = self.z_norm_mode.value
        return d

def brow_feature(
    landmarks: Landmarks,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454
) -> BrowFeatures:
    def xy(i: int) -> Tuple[float, float]:
        x, y, _ = landmarks[i]
        return x, y

    def dist_xy(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        ax, ay = a; bx, by = b
        return math.hypot(ax - bx, ay - by)

    def safe_div(a: float, b: float, eps: float = 1e-9) -> float:
        return a / b if abs(b) > eps else float("nan")

    # -------- 눈썹 인덱스 정의 --------
    # 대략적인 눈썹 앞머리~꼬리:  brow_left = [70, 63, 105], brow_right = [336, 296, 334]
    # 중앙까지 고려한 굵기 측정용:  brow_mid_L = 66, brow_mid_R = 300
    
    face_width  = dist_xy(xy(234), xy(454))
    face_height = dist_xy(xy(10),  xy(152))
    # 굵기 = 위쪽과 아래쪽 점 간 거리 L : 70-46, 63-53, 105-52, 66-65, 107-55 / R : 336-285, 296-295, 334-282, 293-283, 300-276
    left_thickness  = safe_div(np.mean([dist_xy(xy(70), xy(46)),
                                        dist_xy(xy(63), xy(53)),
                                        dist_xy(xy(105), xy(52)),
                                        dist_xy(xy(66), xy(65)),
                                        dist_xy(xy(107), xy(55))]), face_height)
    right_thickness = safe_div(np.mean([dist_xy(xy(336), xy(285)),
                                        dist_xy(xy(296), xy(295)),
                                        dist_xy(xy(334), xy(282)),
                                        dist_xy(xy(293), xy(283)),
                                        dist_xy(xy(300), xy(276))]), face_height)
                            
    # 길이 = 앞머리~꼬리 유클리드 거리
    left_length  = safe_div(dist_xy(xy(70), xy(107)), face_width)
    right_length = safe_div(dist_xy(xy(336), xy(300)), face_width)

    # 꼬리 기울기
    def brow_tail_tilt_deg(inner_idx: int, outer_idx: int) -> float:
        ix, iy = xy(inner_idx); ox, oy = xy(outer_idx)
        dx = ox - ix
        dy = oy - iy
        # 좌우 비대칭 제거: abs(dx)로 x방향을 항상 양(→)으로 정규화
        tilt = math.degrees(math.atan2(dy, abs(dx)))  # (-90, 90)
        # 이미지 좌표에서 위로 갈수록 y가 작으므로 dy<0 => tilt<0 => 꼬리 올라감
        return tilt

    left_tail_angle  = brow_tail_tilt_deg(107, 70)
    right_tail_angle = brow_tail_tilt_deg(336, 300)

    # 일자형 여부 = 앞/꼬리/중간 세 점의 곡률 (2차항 계수 abs)
    def brow_flatness(indices) -> float:
        pts = [xy(i) for i in indices]
        if len(pts) < 3:
            return float("nan")
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        try:
            coef = np.polyfit(xs, ys, deg=2)  # ys ≈ ax² + bx + c
            return abs(coef[0])
        except Exception:
            return float("nan")

    flatness_L = brow_flatness([70, 105, 107])
    flatness_R = brow_flatness([336, 300, 334])

    # 양 눈썹 사이 거리 (중앙점 기준)
    brow_distance = safe_div(dist_xy(xy(107), xy(336)), face_width)

    # 눈썹-눈 거리 (눈썹 중간 ~ 눈 중간)
    brow_eye_gap_L = safe_div(dist_xy(xy(52), xy(159)), face_height)
    brow_eye_gap_R = safe_div(dist_xy(xy(295), xy(386)), face_height)

    return BrowFeatures(
        left_brow_thickness=left_thickness,
        right_brow_thickness=right_thickness,
        left_brow_length=left_length,
        right_brow_length=right_length,
        left_brow_tail_angle=left_tail_angle,
        right_brow_tail_angle=right_tail_angle,
        left_brow_flatness=flatness_L,
        right_brow_flatness=flatness_R,
        brow_distance=brow_distance,
        brow_eye_gap_L=brow_eye_gap_L,
        brow_eye_gap_R=brow_eye_gap_R,
        z_norm_mode=z_norm_mode
    )

def extract_brow_from_image(
    image_path: str,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454,
    save_debug: bool = False,
) -> BrowFeatures:
    """
    이미지 경로를 받아 눈썹 특징을 추출하는 편의 함수.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {image_path}")
    lms = extract_facemesh_landmarks(img)

    if save_debug:
        _save_debug_outputs(img, lms, image_path)

    return brow_feature(lms, z_norm_mode=z_norm_mode)


def extract_brow_from_landmarks(
    landmarks: Landmarks,
    z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454
) -> BrowFeatures:
    """이미 구한 랜드마크로부터 눈썹 특징만 추출."""
    return brow_feature(landmarks, z_norm_mode=z_norm_mode)

#################### 눈썹 ####################


# #################### 턱 ####################
# @dataclass(frozen=True)
# class ChinFeatures:
#     chin_length: float     # 턱 길이
#     chin_z: float          # 턱 돌출/후퇴 정도(깊이)
#     chin_w: float          # 턱 폭
#     chin_sharpness: float  # 턱 끝의 각/날카로움
#     z_norm_mode: ZNormMode

#     def to_dict(self) -> dict:
#         d = asdict(self)
#         d["z_norm_mode"] = self.z_norm_mode.value
#         return d


# def chin_feature(
#     landmarks: Landmarks,
#     z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454
# ) -> ChinFeatures:
#     """
#     입력: MediaPipe FaceMesh 인덱스 기반 {(idx): (x, y, z_raw)}
#     출력: ChinFeatures(chin_length, chin_z, chin_w, chin_sharpness, z_norm_mode)

#     ⚠️ 템플릿: 수식/인덱스는 전부 TODO로 남겨둠.
#        - chin_length: 예) 턱끝~코/입/미간/이마 등 기준선까지의 세로 거리
#        - chin_z     : 예) 턱끝 z - 주변 평균 z (혹은 기준 평면 대비)
#        - chin_w     : 예) 좌/우 하악선 기준 폭을 얼굴폭으로 정규화
#        - chin_sharpness: 예) 턱끝 부근 곡률/각도(세 점 각도 또는 선분-선분 각)
#     """
#     def xy(i: int) -> Tuple[float, float]:
#         x, y, _ = landmarks[i]
#         return x, y

#     def z_raw(i: int) -> float:
#         return landmarks[i][2]

#     # z 정규화 스케일
#     z_scale = _compute_z_scale(landmarks, z_norm_mode)

#     def z(i: int) -> float:
#         return _z_norm(z_raw(i), z_scale)

#     # ---------- TODO: 아래 인덱스/수식은 사용자 설계에 맞게 채우세요 ----------
#     # 예시로 자주 쓰이는 지표(설정만, 실제 사용은 직접 결정):
#     # chin_tip = 152             # 턱끝
#     # forehead = 10              # 이마 상단 기준점
#     # mouth_center = 13 or 14    # 입 중앙 근처
#     # jaw_left, jaw_right = 234, 454  # 얼굴 좌/우 폭 기준
#     #
#     # 세부 인덱스는 사용자가 정한 표준에 맞게 교체하세요.

#     # 1) 턱 길이 (세로 척도와 곱/나눔 등은 사용자가 결정)
#     # chin_length = _dist_xy(xy(chin_tip), xy(mouth_center))              # TODO: 정의
#     chin_length = float("nan")  # TODO: 턱 길이 정의

#     # 2) 턱 z (돌출/후퇴)
#     # 예) chin_z = z(chin_tip) - mean(z(주변 하악선/볼 부위))
#     chin_z = float("nan")       # TODO: 턱 z 정의

#     # 3) 턱 폭 (스케일 불변화를 원하면 얼굴폭으로 나눔)
#     # chin_w = _safe_div(_dist_xy(xy(jaw_left), xy(jaw_right)),
#     #                    _dist_xy(xy(234), xy(454)))                      # TODO
#     chin_w = float("nan")       # TODO: 턱 폭 정의

#     # 4) 턱 끝 샤프니스 (각도/곡률/정규화 등 방식 선택)
#     # 예) 세 점 각도: angle(턱끝 주변 좌/우 포인트, 턱끝)
#     chin_sharpness = float("nan")  # TODO: 턱 샤프니스 정의
#     # --------------------------------------------------------------------

#     return ChinFeatures(
#         chin_length=chin_length,
#         chin_z=chin_z,
#         chin_w=chin_w,
#         chin_sharpness=chin_sharpness,
#         z_norm_mode=z_norm_mode
#     )


# def extract_chin_from_image(
#     image_path: str,
#     z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454,
#     save_debug: bool = False,
# ) -> ChinFeatures:
#     """
#     이미지 경로를 받아 턱 특징을 추출하는 편의 함수.
#     디버그 저장(save_debug)은 기존 facemesh 저장 로직 재사용.
#     """
#     img = cv2.imread(image_path)
#     if img is None:
#         raise FileNotFoundError(f"이미지를 열 수 없습니다: {image_path}")
#     lms = extract_facemesh_landmarks(img)

#     if save_debug:
#         _save_debug_outputs(img, lms, image_path)

#     return chin_feature(lms, z_norm_mode=z_norm_mode)


# def extract_chin_from_landmarks(
#     landmarks: Landmarks,
#     z_norm_mode: ZNormMode = ZNormMode.FACE_WIDTH_234_454
# ) -> ChinFeatures:
#     """이미 구한 랜드마크로부터 턱 특징만 추출."""
#     return chin_feature(landmarks, z_norm_mode=z_norm_mode)
# #################### 턱 ####################