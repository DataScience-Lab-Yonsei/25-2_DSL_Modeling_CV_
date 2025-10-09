# Jupyter notebook 셀
from extract_features import (extract_cheekbone_from_image, 
                              extract_chin_from_image, 
                              extract_mouth_from_image, 
                              extract_nose_from_image, 
                              extract_eye_from_image,
                              extract_brow_from_image,
                              ZNormMode)
from face_features import classify_from_stats_csv
import os, csv
import pandas as pd

#==========================
# 로더: 파일을 최대한 유연하게 읽기
# =========================
def _read_with_pandas(path):
    # 여러 구분자/엔진 시도
    tries = [
        dict(sep=",", engine="python"),
        dict(sep=",", engine="c"),
        dict(sep="\t", engine="python"),
        dict(sep=None, engine="python"),  # 자동 감지
    ]
    for kw in tries:
        try:
            df = pd.read_csv(
                path, encoding="utf-8-sig", dtype=str, keep_default_na=False, **kw
            )
            # 최소 3열 이상이면 성공으로 간주
            if df.shape[1] >= 3:
                return df
        except Exception:
            continue
    return None

def _read_with_csv_module(path):
    # csv.reader로 원시 파싱 (따옴표/멀티라인 안전)
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        rows = [r for r in reader]

    # 헤더 찾기: 3칸 이상이고 '부위/특징/해석' 단어 포함 가능성이 있는 행 우선
    header_idx, header = None, None
    for i, r in enumerate(rows):
        if len(r) >= 3 and any("부위" in (x or "") for x in r):
            header_idx, header = i, r
            break
    if header is None:
        # 가장 처음 3칸 이상인 행을 헤더로
        for i, r in enumerate(rows):
            if len(r) >= 3:
                header_idx, header = i, r
                break
    if header is None:
        raise ValueError("헤더를 찾을 수 없습니다. 파일 형식을 확인하세요.")

    # 길이 맞추기
    maxlen = max(len(header), max((len(r) for r in rows[header_idx+1:]), default=len(header)))
    header = [(x or "").strip().replace("\ufeff","") for x in header] + [""]*(maxlen - len(header))

    data = []
    for r in rows[header_idx+1:]:
        r = [(x or "").strip() for x in r] + [""]*(maxlen - len(r))
        # 완전 빈 행은 스킵
        if any(cell for cell in r):
            data.append(r)

    df = pd.DataFrame(data, columns=header)
    return df

def read_flexible_table(paths):
    # 경로 결정
    path = None
    for p in paths:
        if os.path.exists(p):
            path = p
            break
    if path is None:
        # 후보 중 첫 번째로 시도 (없어도 오류 메시지를 명확히)
        path = paths[0]

    # 1차: pandas로 시도
    df = _read_with_pandas(path)
    if df is None or df.shape[1] < 3:
        # 2차: csv 모듈로 시도
        df = _read_with_csv_module(path)

    # 컬럼 정리: 공백/BOM 제거
    df.columns = df.columns.astype(str).str.strip().str.replace("\ufeff", "", regex=False)

    # 내용이 전부 빈 컬럼 드롭
    drop_cols = [c for c in df.columns if df[c].astype(str).str.strip().eq("").all()]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    return df


# =========================
# 컬럼 매핑: '부위', '특징', '해석' 자동 감지
# =========================
def resolve_columns(df: pd.DataFrame):
    """
    '부위'(선택), '특징'(필수), '해석'(필수)을 유연하게 자동 감지.
    - 키워드(동의어) 우선 탐색
    - 해석: 가장 긴 텍스트 열(중앙값 길이 기준)
    - 특징: 해석 제외 열 중 가장 짧은 텍스트 열
    - 부위: 남은 열 중 유니크 비율이 낮은(카테고리성) 열, 없으면 None
    """
    cols = list(df.columns)
    norm = {c: str(c).strip().lower().replace(" ", "") for c in cols}

    def pick_contains(keys):
        for c in cols:
            n = norm[c]
            if any(k in n for k in keys):
                return c
        return None

    # 동의어/유사어 세트
    buwi_keys   = ["부위", "부위명", "영역", "파트", "분류", "카테고리", "category", "cat", "type"]
    feat_keys   = ["특징", "특성", "라벨", "키워드", "항목", "feature", "trait", "label", "keyword", "키워드"]
    interp_keys = ["해석", "해설", "설명", "의미", "내용", "비고", "comment", "notes", "text", "summary", "desc"]

    col_buwi   = pick_contains(buwi_keys)
    col_feat   = pick_contains(feat_keys)
    col_interp = pick_contains(interp_keys)

    # 해석 미검출 → 텍스트가 가장 긴 열(중앙값 길이)
    if col_interp is None:
        med_lens = {c: df[c].astype(str).str.len().median() for c in cols}
        col_interp = max(med_lens, key=med_lens.get)

    # 특징 미검출 → 해석 제외 열 중 텍스트 가장 짧은 열
    if col_feat is None:
        candidates = [c for c in cols if c != col_interp]
        if candidates:
            med_lens = {c: df[c].astype(str).str.len().median() for c in candidates}
            col_feat = min(med_lens, key=med_lens.get)
        else:
            col_feat = None  # 안전

    # 부위 미검출 → 남은 열 중 카테고리성(유니크 비율 낮은) 열 추정
    if col_buwi is None:
        candidates = [c for c in cols if c not in {col_feat, col_interp}]
        if candidates:
            n = len(df)
            uniq_ratio = {c: (df[c].astype(str).nunique() / max(1, n)) for c in candidates}
            # 유니크 비율이 낮은(<= 0.5 등) 열을 우선 고려
            viable = {c: r for c, r in uniq_ratio.items() if r <= 0.5}
            if viable:
                col_buwi = min(viable, key=viable.get)
            else:
                # 전부 고유값이면 부위 없음으로 처리
                col_buwi = None

    # 최종 안전장치: 필수 컬럼 존재 확인
    if col_feat is None or col_interp is None:
        raise KeyError(
            f"필수 컬럼 자동 감지 실패. 후보 열: {list(df.columns)}\n"
            f"감지된 결과 -> 부위:{col_buwi}, 특징:{col_feat}, 해석:{col_interp}"
        )

    return col_buwi, col_feat, col_interp



# =========================
# 매칭 & 저장
# =========================
def match_and_save(input_features, paths, output_path):
    df = read_flexible_table(paths)
    col_buwi, col_feat, col_interp = resolve_columns(df)

    # 정리
    present_cols = [c for c in [col_buwi, col_feat, col_interp] if c is not None]
    for c in present_cols:
        if c not in df.columns:
            raise KeyError(f"필요 컬럼을 찾지 못했습니다: {c} (실제 컬럼들: {list(df.columns)})")

    df[col_feat] = df[col_feat].astype(str).str.strip()
    if col_buwi is not None:
        df[col_buwi] = df[col_buwi].astype(str).str.strip()
    df[col_interp] = df[col_interp].astype(str).str.strip()

    # 완전 빈 특징 제거
    df = df[df[col_feat] != ""]

    # 입력 특징 정규화
    feats = [str(x).strip() for x in input_features]

    # 매칭
    matched = df[df[col_feat].isin(feats)].copy()

    # 보기 좋게 정렬(부위는 있을 때만)
    order = [c for c in [col_buwi, col_feat, col_interp] if (c is not None and c in matched.columns)]
    matched = matched[order] if order else matched

    # 저장 폴더 생성
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    matched.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("🔎 감지된 컬럼명:", {"부위": col_buwi, "특징": col_feat, "해석": col_interp})
    print(f"✅ 해설 CSV 저장 완료: {output_path} (총 {len(matched)}행)")
    if matched.empty:
        print("⚠️ 매칭된 행이 없습니다. 입력 특징/CSV의 표기(공백/철자)를 확인하세요.")
        # 디버그: 상위 10개 고유 특징 후보 출력
        print("예시 특징 값 상위 10개:", df[col_feat].dropna().unique()[:10])
    else:
        # 콘솔 요약
        for _, r in matched.iterrows():
            f = r[col_feat]
            h = r[col_interp]
            print(f"{f} → {h[:140]}{'…' if len(h) > 140 else ''}")

    return matched



def extract_feats(image_path, 
                  z_norm_mode=ZNormMode.FACE_WIDTH_234_454, 
                  save_debug=False,
                  stats_csv_path="feature_stats/feature_thresholds.csv",
                  is_male=True,
                  k=0.5,
                  neutral_policy="skip",
                  return_meta=True):
    # 기능 실행
    cheek_feats = extract_cheekbone_from_image(image_path, 
                                        z_norm_mode=z_norm_mode,
                                        save_debug=save_debug)
    chin_feats = extract_chin_from_image(image_path, 
                                        z_norm_mode=z_norm_mode,
                                        save_debug=save_debug)
    mouth_feats = extract_mouth_from_image(image_path, 
                                        z_norm_mode=z_norm_mode,
                                        save_debug=save_debug)
    nose_feats = extract_nose_from_image(image_path, 
                                        z_norm_mode=z_norm_mode,
                                        save_debug=save_debug)
    eye_feats = extract_eye_from_image(image_path, 
                                        z_norm_mode=z_norm_mode,
                                        save_debug=save_debug)
    brow_feats = extract_brow_from_image(image_path, 
                                        z_norm_mode=z_norm_mode,
                                        save_debug=save_debug)

    print(cheek_feats.to_dict())
    print(chin_feats.to_dict())
    print(mouth_feats.to_dict())
    print(nose_feats.to_dict())
    print(eye_feats.to_dict())
    print(brow_feats.to_dict())

    sample = {
        "eyes": eye_feats.to_dict(),
        "brow": brow_feats.to_dict(),
        "nose": nose_feats.to_dict(),
        "mouth": mouth_feats.to_dict(),
        "chin": chin_feats.to_dict(),
        "cheekbone": cheek_feats.to_dict()
    }

    labels, meta = classify_from_stats_csv(
        sample,
        stats_csv_path=stats_csv_path,
        is_male=is_male,   # 남자면 True, 여자면 False
        k=k,          # 표준편차 0.5배 마진
        neutral_policy=neutral_policy,
        return_meta=return_meta
    )

    print(labels)
    print(meta)

    return labels, meta

def Gwansang(image_path, 
            z_norm_mode=ZNormMode.FACE_WIDTH_234_454, 
            save_debug=False,
            stats_csv_path="feature_stats/feature_thresholds.csv",
            is_male=True,
            k=0.5,
            neutral_policy="skip",
            return_meta=True
            ):
    
    labels, meta = extract_feats(image_path, 
                                z_norm_mode=z_norm_mode, 
                                save_debug=save_debug,
                                stats_csv_path=stats_csv_path,
                                is_male=is_male,
                                k=k,
                                neutral_policy=neutral_policy,
                                return_meta=return_meta)
    
    base = os.path.splitext(os.path.basename(image_path))[0]
    CANDIDATE_PATHS = ["관상백과_useful.csv"]
    OUTPUT_PATH = f"facemesh_out/{base}/{base}의 관상.csv"

    matched_df = match_and_save(input_features=labels, 
                                paths=CANDIDATE_PATHS,
                                output_path=OUTPUT_PATH)
    
    return labels, meta, matched_df