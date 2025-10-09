#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, math, shutil, argparse, json, time, hashlib
from pathlib import Path
import numpy as np
import cv2
from tqdm.auto import tqdm
import torch
import faiss

# =========================
# 공용 유틸
# =========================
def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True); return str(p)
def rel(p, root): return str(Path(p).resolve().relative_to(Path(root).resolve()))
def md5_list(lst):
    h = hashlib.md5()
    for s in lst: h.update(s.encode("utf-8"))
    return h.hexdigest()

# =========================
# 0) 고퀄 필터
# =========================
HQ = dict(
    MIN_SHORT_SIDE  = 180,    # 이미지 짧은변 >= 180px (또는 얼굴 짧은변 >= 140px 중 하나)
    MIN_FACE_PIX    = 140,
    MIN_FACE_RATIO  = 0.12,   # 얼굴 영역 / 전체 영역
    MIN_LAPLACE_VAR = 80.0,   # 선명도
    BRIGHT_MIN      = 55.0,   # 노출 평균 범위
    BRIGHT_MAX      = 235.0,
    MIN_CONTRAST_SD = 20.0,   # 명암대비(표준편차)
    MIN_DET_SCORE   = 0.70,   # 검출 신뢰도
    MAX_ROLL_DEG    = 15.0,   # 기울기(roll)
)

def eye_roll_deg(face):
    kps = getattr(face, "kps", None)
    if kps is None or len(kps) < 2: return 0.0
    (lx,ly), (rx,ry) = kps[0], kps[1]
    return float(math.degrees(math.atan2(ry-ly, rx-lx)))

def largest_face(faces):
    return max(faces, key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))

def lap_var(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def gender_from_rel(relpath: str):
    rp = relpath.replace("\\","/").lower()
    if rp.startswith("female/"): return "female"
    if rp.startswith("male/"):   return "male"
    return "unknown"

def run_hq_filter(src_root, keep_root, rej_root):
    ensure_dir(keep_root); ensure_dir(rej_root)

    from insightface.app import FaceAnalysis
    CTX = 0 if torch.cuda.is_available() else -1
    app = FaceAnalysis(name='buffalo_l')
    app.prepare(ctx_id=CTX, det_size=(640,640))

    exts = ("*.jpg","*.jpeg","*.png","*.webp","*.bmp")
    files = []
    for e in exts:
        files += list(Path(src_root).rglob(e))

    kept = rej = 0
    for p in tqdm(files, desc="HQ filter"):
        p = str(p)
        img = cv2.imread(p)
        if img is None:
            dst = Path(rej_root)/rel(p, src_root)
            ensure_dir(dst.parent); shutil.copy2(p, dst); rej += 1; continue

        h,w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = app.get(img[:, :, ::-1])  # RGB 입력
        if not faces:
            dst = Path(rej_root)/rel(p, src_root)
            ensure_dir(dst.parent); shutil.copy2(p, dst); rej += 1; continue
        f = largest_face(faces)
        x1,y1,x2,y2 = map(int, f.bbox)
        fw, fh = max(1, x2-x1), max(1, y2-y1)

        # 해상도 or 얼굴크기
        if (min(h,w) < HQ["MIN_SHORT_SIDE"]) and (min(fw,fh) < HQ["MIN_FACE_PIX"]):
            dst = Path(rej_root)/rel(p, src_root); ensure_dir(dst.parent); shutil.copy2(p, dst); rej += 1; continue

        face_ratio = (fw*fh)/(w*h)
        if face_ratio < HQ["MIN_FACE_RATIO"]:
            dst = Path(rej_root)/rel(p, src_root); ensure_dir(dst.parent); shutil.copy2(p, dst); rej += 1; continue

        lv = lap_var(gray)
        if lv < HQ["MIN_LAPLACE_VAR"]:
            dst = Path(rej_root)/rel(p, src_root); ensure_dir(dst.parent); shutil.copy2(p, dst); rej += 1; continue

        mean, sd = float(gray.mean()), float(gray.std())
        if not (HQ["BRIGHT_MIN"] <= mean <= HQ["BRIGHT_MAX"]) or sd < HQ["MIN_CONTRAST_SD"]:
            dst = Path(rej_root)/rel(p, src_root); ensure_dir(dst.parent); shutil.copy2(p, dst); rej += 1; continue

        det = float(getattr(f, "det_score", 1.0))
        if det < HQ["MIN_DET_SCORE"]:
            dst = Path(rej_root)/rel(p, src_root); ensure_dir(dst.parent); shutil.copy2(p, dst); rej += 1; continue

        roll = abs(eye_roll_deg(f))
        if roll > HQ["MAX_ROLL_DEG"]:
            dst = Path(rej_root)/rel(p, src_root); ensure_dir(dst.parent); shutil.copy2(p, dst); rej += 1; continue

        # 통과 → keep
        dst = Path(keep_root)/rel(p, src_root)
        ensure_dir(dst.parent); shutil.copy2(p, dst); kept += 1

    total = kept + rej
    print(f"[HQ] total={total} | keep={kept} ({(kept/max(total,1))*100:.1f}%) | reject={rej}")

# =========================
# 1) 임베딩 + 캐시 + (옵션) 인덱스
# =========================
def list_keep_images(keep_root, gender):
    root = Path(keep_root)/gender
    exts = (".jpg",".jpeg",".png",".webp",".bmp")
    out = []
    for p,_,fs in os.walk(root):
        parts = Path(p).parts
        if any(s.startswith("_dups_") or s=="_no_face" for s in parts):
            continue
        for fn in fs:
            if fn.lower().endswith(exts):
                out.append(str(Path(p)/fn))
    return sorted(out)

def run_embed(keep_root, cache_root, save_index=True, tta_flip=False):
    ensure_dir(cache_root)
    from insightface.app import FaceAnalysis
    providers = ['CUDAExecutionProvider','CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']
    app = FaceAnalysis(name='buffalo_l', providers=providers)
    ctx = 0 if torch.cuda.is_available() else -1
    app.prepare(ctx_id=ctx, det_size=(640,640))
    print(f"[Init] InsightFace ctx={'gpu' if ctx==0 else 'cpu'}")

    for gender in ["female","male"]:
        paths = list_keep_images(keep_root, gender)
        if not paths: 
            print(f"[{gender}] no images → skip")
            continue

        P = Path(cache_root)
        paths_txt = P/f"paths_{gender}.txt"
        emb_npy   = P/f"embeddings_{gender}.npy"
        meta_json = P/f"meta_{gender}.json"
        faiss_idx = P/f"faiss_cosine_{gender}.index"

        old_paths, old_emb = [], None
        if paths_txt.exists() and emb_npy.exists():
            old_paths = [l.strip() for l in paths_txt.read_text().splitlines() if l.strip()]
            try: old_emb = np.load(emb_npy).astype("float32")
            except: old_emb = None

        new_emb, new_paths, reuse = [], [], 0
        old_index = {p:i for i,p in enumerate(old_paths)} if (old_paths and old_emb is not None) else {}

        for p in tqdm(paths, desc=f"[{gender}] embed/cache"):
            if p in old_index:
                i = old_index[p]
                if 0 <= i < (len(old_emb) if old_emb is not None else 0):
                    new_emb.append(old_emb[i]); new_paths.append(p); reuse += 1
                    continue
            img = cv2.imread(p)
            if img is None: continue
            faces = app.get(img)  # BGR 그대로
            if not faces: continue
            f = largest_face(faces)
            emb = f.normed_embedding.astype('float32')
            if tta_flip:
                img2 = cv2.flip(img, 1); faces2 = app.get(img2)
                if faces2:
                    f2 = largest_face(faces2)
                    emb = emb + f2.normed_embedding.astype('float32')
                    emb = emb / (np.linalg.norm(emb)+1e-9)
            new_emb.append(emb); new_paths.append(p)

        if not new_emb:
            print(f"[{gender}] no embeddings → skip")
            continue

        db = np.vstack(new_emb).astype('float32')
        paths_txt.write_text("\n".join(new_paths), encoding="utf-8")
        np.save(emb_npy, db)

        meta = dict(dataset_dir=str(Path(keep_root)/gender), cache_base=str(cache_root),
                    gender=gender, count=int(db.shape[0]), dim=int(db.shape[1]),
                    arcface_preset="buffalo_l/w600k_r50", tta_flip=bool(tta_flip),
                    ctx="gpu" if ctx==0 else "cpu", created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    paths_md5=md5_list(new_paths))
        meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{gender}] saved: db={db.shape} | reused {reuse} / new {len(new_paths)-reuse}")

        if save_index:
            dbn = db.copy(); faiss.normalize_L2(dbn)
            idx = faiss.IndexFlatIP(dbn.shape[1]); idx.add(dbn)
            faiss.write_index(idx, str(faiss_idx))
            print(f"[{gender}] FAISS index saved → {faiss_idx}")

# =========================
# 2) FaceID 기반 중복 이동
# =========================
def load_cache(cache_root, gender):
    P = Path(cache_root)
    paths = [l.strip() for l in (P/f"paths_{gender}.txt").read_text().splitlines() if l.strip()]
    emb   = np.load(P/f"embeddings_{gender}.npy").astype('float32')
    dbn = emb.copy(); faiss.normalize_L2(dbn)
    idx_path = P/f"faiss_cosine_{gender}.index"
    index = faiss.read_index(str(idx_path)) if idx_path.exists() else faiss.IndexFlatIP(dbn.shape[1])
    if not idx_path.exists(): index.add(dbn)
    return paths, dbn, index

def move_dups(groups, keep_root, gender, preview=True):
    root = Path(keep_root)/gender
    dups_dir = root/"_dups_faceid"; dups_dir.mkdir(parents=True, exist_ok=True)
    moved = 0
    for g in groups:
        # 대표는 첫번째, 나머지 이동
        for f in g[1:]:
            if preview: continue
            dst = dups_dir/Path(f).name
            i = 0
            while dst.exists():
                dst = dups_dir/(Path(f).stem+f"_{i}"+Path(f).suffix)
                i += 1
            shutil.move(f, dst); moved += 1
    print(f"[{gender}] moved duplicates: {moved} (preview={preview})")

def run_dedupe(keep_root, cache_root, gender, k_nn=3, cos_th=0.985, preview=True):
    paths, dbn, index = load_cache(cache_root, gender)
    groups, visited = [], set()
    for i in range(0, len(paths), 2048):
        q = dbn[i:i+2048]
        D,I = index.search(q, k_nn)
        for j,row in enumerate(I):
            anchor = i+j
            if anchor in visited: continue
            tmp = [paths[anchor]]
            for nb, sim in zip(row[1:], D[j][1:]):
                if nb < 0: continue
                if float(sim) >= cos_th:
                    tmp.append(paths[nb]); visited.add(nb)
            visited.add(anchor)
            if len(tmp) > 1: groups.append(tmp)
    print(f"[{gender}] groups={len(groups)}")
    move_dups(groups, keep_root, gender, preview)

# =========================
# CLI
# =========================
def main():
    ap = argparse.ArgumentParser(description="Dataset pipeline: HQ filter → Embedding → Dedupe")
    ap.add_argument("--src_root",  default="./data/raw")
    ap.add_argument("--keep_root", default="./data/keep")
    ap.add_argument("--rej_root",  default="./data/rejects")
    ap.add_argument("--cache_root",default="./caches")
    ap.add_argument("--no_index", action="store_true")
    ap.add_argument("--tta_flip", action="store_true")
    ap.add_argument("--dedupe_gender", choices=["female","male","both"], default="both")
    ap.add_argument("--cos_th", type=float, default=0.985)
    ap.add_argument("--k_nn", type=int, default=3)
    ap.add_argument("--preview", type=lambda s:s.lower()!="false", default="true")
    ap.add_argument("--skip_hq", action="store_true")
    ap.add_argument("--skip_embed", action="store_true")
    args = ap.parse_args()

    if not args.skip_hq:
        run_hq_filter(args.src_root, args.keep_root, args.rej_root)

    if not args.skip_embed:
        run_embed(args.keep_root, args.cache_root, save_index=(not args.no_index), tta_flip=args.tta_flip)

    if args.dedupe_gender in ("female","both"):
        run_dedupe(args.keep_root, args.cache_root, "female", k_nn=args.k_nn, cos_th=args.cos_th, preview=args.preview)
    if args.dedupe_gender in ("male","both"):
        run_dedupe(args.keep_root, args.cache_root, "male",   k_nn=args.k_nn, cos_th=args.cos_th, preview=args.preview)

if __name__ == "__main__":
    main()
