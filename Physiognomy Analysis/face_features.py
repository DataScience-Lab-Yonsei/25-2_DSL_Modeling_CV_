# -*- coding: utf-8 -*-
"""
face_features.py  (stats-only, margin-aware)

입력:
  - feature dicts (eyes, brow, nose, mouth, chin) 5종
  - 단 하나의 CSV: feature_thresholds.csv (통계치)
    * 열 이름은 유연하게 인식: key/name/metric/feature, mean/avg/mu, std/stdev/sigma,
      p25/q25, p75/q75, p10/p90, iqr 등 중 있는 것만 사용
출력:
  - 얼굴 특징 라벨 리스트(예: ["큰 눈", "가는 눈썹", "눈꼬리가 올라간 눈", ...])

핵심 아이디어:
  - 기준값 T는 통계치의 'mean'(또는 대체 열)을 기본으로 사용
  - 마진을 두어 중립 구간을 생성
    · x > T  →  x > T + margin  일 때만 "크다" 라벨
    · x < T  →  x < T - margin  일 때만 "작다" 라벨
    · 그 사이(중립)는 기본적으로 라벨 생략(neutral_policy='skip')
  - margin 계산은 선택:
    · mode='std': margin = k * std                           (기본)
    · mode='iqr': margin = k * (p75 - p25)
    · mode='quantile': margin = 0.5 * (p90 - p10) * k
    · mode='pct': margin = pct * |mean|
    · mode='abs': 고정 절대값

빠른 사용법:
    from face_features import classify_from_stats_csv

    labels, meta = classify_from_stats_csv(
        sample={'eyes':..., 'brow':..., 'nose':..., 'mouth':..., 'chin':...},
        stats_csv_path="feature_thresholds.csv",
        margin_mode="std", k=0.5, neutral_policy="skip", return_meta=True
    )
"""

import csv
from typing import Dict, Any, List, Tuple

# -----------------------------
# CSV 로더 (성별 구분)
# -----------------------------

def load_gendered_stats(csv_path: str, is_male: bool) -> dict:
    stats = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row["feature"].strip()
            stats[key] = {
                "mu_male": float(row["mu_male"]) if row.get("mu_male") not in (None,"","nan") else None,
                "sd_male": float(row["sd_male"]) if row.get("sd_male") not in (None,"","nan") else None,
                "mu_female": float(row["mu_female"]) if row.get("mu_female") not in (None,"","nan") else None,
                "sd_female": float(row["sd_female"]) if row.get("sd_female") not in (None,"","nan") else None,
            }
    return stats

# -----------------------------
# 마진 함수
# -----------------------------

def get_threshold_and_margin(key: str, stats: Dict[str, Dict[str, float]], k: float, fallback_mu: float, fallback_sd: float) -> Tuple[float, float]:
    s = stats.get(key, {})
    mu = s.get("mu", fallback_mu)
    sd = s.get("sd", fallback_sd)
    margin = k * sd if sd is not None else 0.0
    return mu, margin

def gt_with_margin(x, T, margin): return x > (T + margin)
def lt_with_margin(x, T, margin): return x < (T - margin)

# -----------------------------
# 메인 분류기 (통계치만 사용)
# -----------------------------

# ===[ helpers for gendered thresholds ]========================================
from typing import Dict, Any, List, Tuple

def _to_float(x, default=None):
    try:
        return float(x)
    except Exception:
        return default

def _get_T_and_m(
    key: str,
    stats: Dict[str, Dict[str, Any]],
    is_male: bool,
    k: float,
    fallback_mu: float,
    fallback_sd: float
) -> Tuple[float, float]:
    """
    stats[key]에서 성별에 맞는 (mu, sd)를 읽어 T=mu, margin=k*sd 로 반환.
    - 우선 'mu','sd' 키가 있으면 그 값을 사용(로더가 미리 성별 반영해 둔 경우).
    - 없으면 mu_male/mu_female, sd_male/sd_female를 직접 참조.
    - 값이 없으면 fallback 사용.
    """
    row = stats.get(key, {}) or {}
    # 1) 이미 성별 반영이 끝난 케이스(로더가 "mu","sd" 저장)
    mu = _to_float(row.get("mu"), None)
    sd = _to_float(row.get("sd"), None)

    # 2) 원본 CSV 열 그대로인 케이스: mu_male/mu_female, sd_male/sd_female
    if mu is None or sd is None:
        if is_male:
            mu = _to_float(row.get("mu_male"), mu)
            sd = _to_float(row.get("sd_male"), sd)
        else:
            mu = _to_float(row.get("mu_female"), mu)
            sd = _to_float(row.get("sd_female"), sd)

    # 3) 최종 fallback
    if mu is None:
        mu = float(fallback_mu)
        print(f"[WARN] '{key}'의 mu가 없어서 fallback {mu} 사용")
    if sd is None:
        sd = float(fallback_sd)
        print(f"[WARN] '{key}'의 sd가 없어서 fallback {sd} 사용")

    margin = float(k) * float(sd)
    return float(mu), float(margin)

def _avg2(a: float, b: float) -> float:
    return (a + b) / 2.0

def _max2(a: float, b: float) -> float:
    return a if a >= b else b

def gt_with_margin(x: float, T: float, margin: float) -> bool:
    return x > (T + margin)

def lt_with_margin(x: float, T: float, margin: float) -> bool:
    return x < (T - margin)

# ===[ UPDATED: gender-aware, std-margin-only ]=================================
def classify_features_from_stats(
    eyes: Dict[str, float],
    brow: Dict[str, float],
    nose: Dict[str, float],
    mouth: Dict[str, float],
    chin: Dict[str, float],
    cheekbone: Dict[str, float],
    *,
    stats: Dict[str, Dict[str, Any]],
    is_male: bool,
    k: float = 0.5,
    neutral_policy: str = "skip",  # 'skip' or 'negative'
    return_meta: bool = False
) -> List[str] | Tuple[List[str], Dict[str, Any]]:
    """
    - 임계값 T는 성별별 평균(mu_{male|female})을 사용
    - 마진은 표준편차(sd_{male|female})에 k를 곱해 사용 (std 고정)
    - x > T + margin 일 때만 '크다', x < T - margin 일 때만 '작다'
    - 사이(중립)는 neutral_policy에 따라 생략하거나 else 라벨로 귀속
    """
    labels: List[str] = []
    meta = {
        "k": k,
        "neutral_policy": neutral_policy,
        "gender": "male" if is_male else "female"
    }

    # ----------------- EYES -----------------
    # 큰/작은 눈
    T, m = _get_T_and_m("eye_area_ratio_TH", stats, is_male, k, 0.006, 0.001)
    L_area, R_area = eyes["left_area_over_face"], eyes["right_area_over_face"]
    L_gt, R_gt = gt_with_margin(L_area, T, m), gt_with_margin(R_area, T, m)
    L_lt, R_lt = lt_with_margin(L_area, T, m), lt_with_margin(R_area, T, m)
    if L_gt and R_gt:
        labels.append("큰 눈")
    elif (L_lt and R_lt) or neutral_policy != "skip":
        labels.append("작은 눈")

    Td, md = _get_T_and_m("eye_area_diff_TH", stats, is_male, k, 0.003, 0.001)
    area_diff = abs(L_area - R_area)
    labels.append("좌우가 크게 차이가 있는 눈" if gt_with_margin(area_diff, Td, md) else None)


    # 둥근/가는 눈 (EAR + 상측 곡률)
    TeL, meL = _get_T_and_m("eye_aspect_ratio_L_TH", stats, is_male, k, 0.33, 0.05)
    TeR, meR = _get_T_and_m("eye_aspect_ratio_R_TH", stats, is_male, k, 0.33, 0.05)
    TcL, mcL = _get_T_and_m("upper_curve_coeff_L_TH", stats, is_male, k, 10.0, 2.0)
    TcR, mcR = _get_T_and_m("upper_curve_coeff_R_TH", stats, is_male, k, 10.0, 2.0)
    T_ear, m_ear = _avg2(TeL, TeR), _max2(meL, meR)
    T_cur, m_cur = _avg2(TcL, TcR), _max2(mcL, mcR)
    ear_mean = _avg2(eyes["left_hw_ratio"], eyes["right_hw_ratio"])
    curv_mean = _avg2(abs(eyes["left_upper_curvature"]), abs(eyes["right_upper_curvature"]))
    if gt_with_margin(ear_mean, T_ear, m_ear) and gt_with_margin(curv_mean, T_cur, m_cur):
        labels.append("둥근 눈")
    elif neutral_policy != "skip":
        labels.append("가는 눈")

    # 삼백/사백안
    # TlL, mlL = _get_T_and_m("sclera_lower_gap_L_TH", stats, is_male, k, 0.01, 0.005)
    # TlR, mlR = _get_T_and_m("sclera_lower_gap_R_TH", stats, is_male, k, 0.01, 0.005)
    # TuL, muL = _get_T_and_m("sclera_upper_gap_L_TH", stats, is_male, k, 0.01, 0.005)
    # TuR, muR = _get_T_and_m("sclera_upper_gap_R_TH", stats, is_male, k, 0.01, 0.005)
    # T_low, m_low = _avg2(TlL, TlR), _max2(mlL, mlR)
    # T_up,  m_up  = _avg2(TuL, TuR), _max2(muL, muR)
    # s_up  = _avg2(eyes["sclera_upper_L"], eyes["sclera_upper_R"])
    # s_low = _avg2(eyes["sclera_lower_L"], eyes["sclera_lower_R"])
    # if (s_up > 0) and gt_with_margin(s_low, T_low, m_low):
    #     labels.append("놀란 눈(사백안)")
    # elif (s_up <= 0) and gt_with_margin(s_low, T_low, m_low):
    #     labels.append("하삼백안")
    # elif gt_with_margin(s_up, T_up, m_up) and (s_low <= 0):
    #     labels.append("상삼백안")

    # 눈꼬리 방향
    TsL, msL = _get_T_and_m("eye_slant_angle_L_TH", stats, is_male, k, 0.0, 3.0)
    TsR, msR = _get_T_and_m("eye_slant_angle_R_TH", stats, is_male, k, 0.0, 3.0)
    T_slant, m_slant = _avg2(TsL, TsR), _max2(msL, msR)
    mean_angle = _avg2(eyes["left_angle_deg"], eyes["right_angle_deg"])
    if lt_with_margin(mean_angle, T_slant, m_slant):
        labels.append("눈꼬리가 올라간 눈")
    elif gt_with_margin(mean_angle, T_slant, m_slant) or neutral_policy != "skip":
        labels.append("눈꼬리가 내려간 눈")

    # 눈 사이 거리
    T_space, m_space = _get_T_and_m("eye_spacing_ratio_TH", stats, is_male, k, 0.28, 0.03)
    if gt_with_margin(eyes["interocular_over_facew"], T_space, m_space):
        labels.append("눈 사이가 넓은 눈")
    elif lt_with_margin(eyes["interocular_over_facew"], T_space, m_space) or neutral_policy != "skip":
        labels.append("눈 사이가 좁은 눈")

    # ----------------- BROWS -----------------
    # 굵/가는
    TtL, mtL = _get_T_and_m("brow_thickness_L_TH", stats, is_male, k, 0.06, 0.02)
    TtR, mtR = _get_T_and_m("brow_thickness_R_TH", stats, is_male, k, 0.06, 0.02)
    T_bth, m_bth = _avg2(TtL, TtR), _max2(mtL, mtR)
    mean_th = _avg2(brow["left_brow_thickness"], brow["right_brow_thickness"])
    labels.append("굵은 눈썹" if gt_with_margin(mean_th, T_bth, m_bth)
                   else ("가는 눈썹" if (lt_with_margin(mean_th, T_bth, m_bth) or neutral_policy!="skip") else None))

    # 길이
    TlL, mlL = _get_T_and_m("brow_length_L_TH", stats, is_male, k, 0.10, 0.03)
    TlR, mlR = _get_T_and_m("brow_length_R_TH", stats, is_male, k, 0.10, 0.03)
    T_blen, m_blen = _avg2(TlL, TlR), _max2(mlL, mlR)
    mean_len = _avg2(brow["left_brow_length"], brow["right_brow_length"])
    labels.append("긴 눈썹" if gt_with_margin(mean_len, T_blen, m_blen)
                   else ("짧은 눈썹" if (lt_with_margin(mean_len, T_blen, m_blen) or neutral_policy!="skip") else None))

    # 각도
    TaL, maL = _get_T_and_m("brow_angle_L_TH", stats, is_male, k, -10.0, 3.0)
    TaR, maR = _get_T_and_m("brow_angle_R_TH", stats, is_male, k, -10.0, 3.0)
    T_bang, m_bang = _avg2(TaL, TaR), _max2(maL, maR)
    mean_ang = _avg2(brow["left_brow_tail_angle"], brow["right_brow_tail_angle"])
    labels.append("내려간 눈썹" if gt_with_margin(mean_ang, T_bang, m_bang) 
                  else ("꼬리가 올라간 눈썹" if (lt_with_margin(mean_ang, T_bang, m_bang) or neutral_policy!="skip") else None))

    # 직선성
    TlL, mlL = _get_T_and_m("brow_linearity_L_TH", stats, is_male, k, 8.0, 2.0)
    TlR, mlR = _get_T_and_m("brow_linearity_R_TH", stats, is_male, k, 8.0, 2.0)
    T_blin, m_blin = _avg2(TlL, TlR), _max2(mlL, mlR)
    mean_lin = _avg2(brow["left_brow_flatness"], brow["right_brow_flatness"])
    labels.append("일자형 눈썹" if gt_with_margin(mean_lin, T_blin, m_blin)
                   else ("초승달형 눈썹" if (lt_with_margin(mean_lin, T_blin, m_blin) or neutral_policy!="skip") else None))

    # 눈썹 사이
    T_bdist, m_bdist = _get_T_and_m("brow_distance_TH", stats, is_male, k, 0.23, 0.03)
    labels.append("사이가 넓은 눈썹" if gt_with_margin(brow["brow_distance"], T_bdist, m_bdist)
                   else ("사이가 좁은 눈썹" if (lt_with_margin(brow["brow_distance"], T_bdist, m_bdist) or neutral_policy!="skip") else None))

    # 눈썹–눈 거리
    TgL, mgL = _get_T_and_m("brow_eye_gap_L_TH", stats, is_male, k, 0.07, 0.02)
    TgR, mgR = _get_T_and_m("brow_eye_gap_R_TH", stats, is_male, k, 0.07, 0.02)
    T_bgap, m_bgap = _avg2(TgL, TgR), _max2(mgL, mgR)
    mean_gap = _avg2(brow["brow_eye_gap_L"], brow["brow_eye_gap_R"])
    labels.append("눈썹과 눈이 붙어있다" if lt_with_margin(mean_gap, T_bgap, m_bgap)
                   else ("눈썹과 눈 사이가 넓다" if (gt_with_margin(mean_gap, T_bgap, m_bgap) or neutral_policy!="skip") else None))

    # ----------------- NOSE -----------------
    T, m = _get_T_and_m("NOSE_HEIGHT_RATIO_TH", stats, is_male, k, 1.2, 0.2)
    labels.append("높은 코" if gt_with_margin(nose["nose_height_ratio"], T, m)
                   else ("낮은 코" if (lt_with_margin(nose["nose_height_ratio"], T, m) or neutral_policy!="skip") else None))

    T, m = _get_T_and_m("NOSE_LENGTH_NORM_TH", stats, is_male, k, 0.32, 0.05)
    labels.append("긴 코" if gt_with_margin(nose["nose_length_norm"], T, m)
                   else ("짧은 코" if (lt_with_margin(nose["nose_length_norm"], T, m) or neutral_policy!="skip") else None))

    T, m = _get_T_and_m("NOSE_WIDTH_MEAN_TH", stats, is_male, k, 0.035, 0.007)
    labels.append("폭이 넓은 코" if gt_with_margin(nose["nose_width_mean"], T, m)
                   else ("폭이 좁은 코" if (lt_with_margin(nose["nose_width_mean"], T, m) or neutral_policy!="skip") else None))

    T, m = _get_T_and_m("ALAR_SIZE_RATIO_TH", stats, is_male, k, 0.26, 0.05)
    labels.append("콧방울이 큰 코" if gt_with_margin(nose["alar_size_ratio"], T, m)
                   else ("콧방울이 작은 코" if (lt_with_margin(nose["alar_size_ratio"], T, m) or neutral_policy!="skip") else None))

    T, m = _get_T_and_m("NOSTRIL_OPENNESS_TH", stats, is_male, k, 0.07, 0.02)
    labels.append("콧구멍이 넓다" if gt_with_margin(nose["nostril_openness_norm"], T, m)
                   else ("콧구멍이 작다" if (lt_with_margin(nose["nostril_openness_norm"], T, m) or neutral_policy!="skip") else None))

    # 코끝 pitch (작을수록 들림)
    T, m = _get_T_and_m("NOSE_TIP_PITCH_UP_TH", stats, is_male, k, 75.0, 5.0)
    labels.append("코끝이 올라간 사람" if lt_with_margin(nose["nose_tip_pitch_deg"], T, m)
                   else ("코끝이 내려간 사람" if (gt_with_margin(nose["nose_tip_pitch_deg"], T, m) or neutral_policy!="skip") else None))

    # ----------------- MOUTH / PHILTRUM -----------------
    T, m = _get_T_and_m("PHILTRUM_WIDTH_TH", stats, is_male, k, 0.045, 0.007)
    labels.append("넓은 인중" if gt_with_margin(mouth["philtrum_width"], T, m)
                   else ("좁은 인중" if (lt_with_margin(mouth["philtrum_width"], T, m) or neutral_policy!="skip") else None))

    T, m = _get_T_and_m("PHILTRUM_DEPTH_TH", stats, is_male, k, -0.02, 0.01)
    labels.append("골이 깊은 인중" if lt_with_margin(mouth["philtrum_depth"], T, m) 
                  else ("얕은 인중" if (gt_with_margin(mouth["philtrum_depth"], T, m) or neutral_policy!="skip") else None))

    T, m = _get_T_and_m("MOUTH_WIDTH_TH", stats, is_male, k, 0.35, 0.05)
    labels.append("큰 입" if gt_with_margin(mouth["mouth_width"], T, m) 
                  else ("작은 입" if (lt_with_margin(mouth["mouth_width"], T, m) or neutral_policy!="skip") else None))

    # --- 얇은/두꺼운 입술 (평균 두께 vs 평균 임계값, 마진=둘 중 큰 값) ---
    Tu, mu = _get_T_and_m("UPPER_LIP_THIN_TH",  stats, is_male, k, 0.03,  0.008)
    Tl, ml = _get_T_and_m("LOWER_LIP_THIN_TH",  stats, is_male, k, 0.035, 0.008)
    T_lip, m_lip = _avg2(Tu, Tl), _max2(mu, ml)

    mean_lip_th = _avg2(mouth["upper_lip_thickness"], mouth["lower_lip_thickness"])
    labels.append(
        "얇은 입술" if lt_with_margin(mean_lip_th, T_lip, m_lip)
        else ("두꺼운 입술" if (gt_with_margin(mean_lip_th, T_lip, m_lip) or neutral_policy != "skip") else None)
    )

    T, m = _get_T_and_m("UPPER_OVER_LOWER_TH", stats, is_male, k, 0.95, 0.05)
    ratio = mouth["upper_lip_thickness"] / max(1e-6, mouth["lower_lip_thickness"])
    labels.append("윗입술이 두꺼운 사람" if gt_with_margin(ratio, T, m) 
                  else ("아랫입술이 두꺼운 사람" if (lt_with_margin(ratio, T, m) or neutral_policy!="skip") else None))

    T, m = _get_T_and_m("MOUTH_CORNER_UP_TH", stats, is_male, k, 0.47, 0.05)
    labels.append("입가가 올라간 입" if lt_with_margin(mouth["mouth_corner_height"], T, m) 
                  else ("입가가 내려간 입" if (gt_with_margin(mouth["mouth_corner_height"], T, m) or neutral_policy!="skip") else None))

    # ----------------- CHEEKBONE (광대뼈) -----------------
    # cb_z: 평균면 대비 돌출(+)
    Tz, mz = _get_T_and_m("CHEEKBONE_Z_TH", stats, is_male, k, 0.0, 0.05)
    labels.append(
        "광대뼈가 높다" if gt_with_margin(cheekbone["cb_z"], Tz, mz)
        else ("광대뼈가 낮다" if (lt_with_margin(cheekbone["cb_z"], Tz, mz) or neutral_policy != "skip") else None)
    )

    # cb_h: 아래 방향 크기 ((dist(33,50)+dist(263,280))/2 * dist(10,152))
    Th, mh = _get_T_and_m("CHEEKBONE_H_TH", stats, is_male, k, 0.10, 0.02)
    labels.append(
        "광대뼈가 아래로 크다" if gt_with_margin(cheekbone["cb_h"], Th, mh)
        else None)

    # cb_w: 좌우 폭 (dist(50,280)/dist(234,454))
    Tw, mw = _get_T_and_m("CHEEKBONE_W_TH", stats, is_male, k, 0.68, 0.05)
    labels.append(
        "광대뼈가 옆으로 크다" if gt_with_margin(cheekbone["cb_w"], Tw, mw)
        else None)
    # ----------------- CHIN -----------------
    T, m = _get_T_and_m("CHIN_LENGTH_TH", stats, is_male, k, 0.20, 0.03)
    labels.append("긴 턱" if gt_with_margin(chin["chin_length"], T, m) 
                  else ("짧은 턱" if (lt_with_margin(chin["chin_length"], T, m) or neutral_policy!="skip") else None))

    T, m = _get_T_and_m("CHIN_Z_TH", stats, is_male, k, 0.04, 0.02)
    labels.append("주걱 턱" if gt_with_margin(chin["chin_z"], T, m)
                   else ("들어간 턱" if (lt_with_margin(chin["chin_z"], T, m) or neutral_policy!="skip") else None))

    # 넓/좁 + 각진/둥근
    Tw, mw = _get_T_and_m("CHIN_WIDTH_TH", stats, is_male, k, 0.70, 0.05)
    if chin["chin_w"] > (Tw + mw):  # 넓은 턱 확신
        T2, m2 = _get_T_and_m("WIDE_ANGULAR_TH", stats, is_male, k, 155.0, 5.0)
        labels.append("넓고 각진 턱" if lt_with_margin(chin["wide_chin_roundness"], T2, m2) 
                      else ("넓고 둥근 턱" if (gt_with_margin(chin["wide_chin_roundness"], T2, m2) or neutral_policy!="skip") else None))
    elif chin["chin_w"] < (Tw - mw):  # 좁은 턱 확신
        T2, m2 = _get_T_and_m("NARROW_SHARP_TH", stats, is_male, k, 150.0, 5.0)
        labels.append("좁고 뾰족한 턱" if lt_with_margin(chin["narrow_chin_roundness"], T2, m2)
                       else ("좁고 둥근 턱" if (gt_with_margin(chin["narrow_chin_roundness"], T2, m2) or neutral_policy!="skip") else None))
    else:
        # 턱 폭이 중립이면 각진/둥근 평가는 생략(혹은 neutral_policy에 따라 else 부여 가능)
        pass

    # 정리
    labels = [x for x in labels if x is not None]

    if return_meta:
        return labels, meta
    return labels


# -----------------------------
# 편의 함수
# -----------------------------

def classify_from_stats_csv(
    sample: Dict[str, Dict[str, float]],
    stats_csv_path: str,
    is_male: bool,
    k: float = 0.5,
    neutral_policy: str = "skip",
    return_meta: bool = False
):
    stats = load_gendered_stats(stats_csv_path, is_male)  # 혹은 당신이 쓰는 로더
    return classify_features_from_stats(
        sample["eyes"], sample["brow"], sample["nose"], sample["mouth"], sample["chin"], sample["cheekbone"],
        stats=stats,
        is_male=is_male,
        k=float(k),
        neutral_policy=neutral_policy,
        return_meta=return_meta,
    )

