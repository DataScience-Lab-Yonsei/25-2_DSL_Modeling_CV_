#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, argparse, sys, random
from pathlib import Path
import numpy as np
import faiss

def load_cache(cache_root, gender):
    P = Path(cache_root)
    paths = [l.strip() for l in (P/f"paths_{gender}.txt").read_text().splitlines() if l.strip()]
    emb   = np.load(P/f"embeddings_{gender}.npy").astype('float32')
    assert emb.shape[0] == len(paths), "paths vs embeddings count mismatch"
    dbn = emb.copy(); faiss.normalize_L2(dbn)
    return np.array(paths), emb, dbn

def pca_reduce(dbn, pca_dim=16):
    Xc = dbn - dbn.mean(axis=0, keepdims=True)
    U,S,Vt = np.linalg.svd(Xc, full_matrices=False)
    Wpca = Vt[:pca_dim].T
    Z = Xc @ Wpca
    # Bias + Z
    X = np.concatenate([np.ones((dbn.shape[0],1), np.float32), Z.astype('float32')], axis=1)
    return X, Wpca, dbn.mean(0)

def active_pair(scores, exposures, dbn, recent, served, pool=400, diversity=0.85):
    N = len(scores)
    over = np.percentile(exposures, 90)
    mask = exposures <= over
    cand = np.where(mask)[0]
    if cand.size < 2: cand = np.arange(N)
    k = min(pool, cand.size)
    abs_s = np.abs(scores[cand])
    sel = np.argpartition(abs_s, k-1)[:k]
    order = cand[sel]
    for _ in range(1200):
        iA, iB = np.random.choice(order, size=2, replace=False)
        key = (min(iA,iB), max(iA,iB))
        if key in served: continue
        if float(np.dot(dbn[iA], dbn[iB])) >= diversity: continue
        return int(iA), int(iB)
    iA,iB = np.random.choice(np.arange(N), size=2, replace=False)
    return int(iA), int(iB)

def weighted_faceid(emb, scores, topk=12):
    idx = np.argsort(-scores)[:topk]
    E = emb[idx].copy()
    # L2 normalize rows
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    w = np.linspace(topk, 1, topk).astype('float32')
    v = (w[:,None]*E).sum(0); v = v/(np.linalg.norm(v)+1e-9)
    return idx, v.astype('float32')

def main():
    ap = argparse.ArgumentParser(description="A/B 월드컵 (PCA+BT, 능동 샘플링)")
    ap.add_argument("--cache_root", default="./caches")
    ap.add_argument("--gender", required=True, choices=["female","male"])
    ap.add_argument("--pca_dim", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.15)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--diversity", type=float, default=0.85)
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--save_top", default="./outs/top_idx.npy")
    ap.add_argument("--save_faceid", default="./outs/faceid.npy")
    args = ap.parse_args()

    paths, emb, dbn = load_cache(args.cache_root, args.gender)
    N = len(paths)
    print(f"[{args.gender}] candidates: {N}")

    X, Wpca, mean_vec = pca_reduce(dbn, args.pca_dim)
    d = X.shape[1]; w = np.zeros(d, dtype='float32')

    def scores_all():
        if np.linalg.norm(w) < 1e-8:
            return (dbn @ dbn.mean(0)).astype('float32')
        return (X @ w).astype('float32')

    exposures = np.zeros(N, np.int32)
    served, recent = set(), []

    print("\n[ Guide ] A:왼쪽 선택 | B:오른쪽 선택 | S:스킵 | Q:종료\n")
    while True:
        s = scores_all()
        iA, iB = active_pair(s, exposures, dbn, recent, served, diversity=args.diversity)
        served.add((min(iA,iB), max(iA,iB)))

        # 터미널 프롬프트
        print(f"\nA) {paths[iA]}\nB) {paths[iB]}")
        choice = input("Pick [A/B/S/Q]: ").strip().lower()
        if choice == 'q': break
        if choice == 's': continue
        if choice not in ('a','b'): continue

        y = 1.0 if choice=='a' else 0.0
        dphi = (X[iA] - X[iB]).astype('float32')
        p = 1.0/(1.0 + np.exp(-float(w @ dphi)))
        grad = (y - p) * dphi - args.l2 * w
        w = w + args.lr * grad

        exposures[[iA,iB]] += 1

    s_final = scores_all()
    top_idx, faceid = weighted_faceid(emb, s_final, topk=args.topk)
    Path(args.save_top).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.save_top, top_idx)
    np.save(args.save_faceid, faceid)
    print(f"\nSaved Top-K → {args.save_top}")
    print(f"Saved FaceID → {args.save_faceid}")

if __name__ == "__main__":
    main()


# 터미널에서 A/B 선택 진행 → 종료(Q)하면 Top-K/FaceID 저장