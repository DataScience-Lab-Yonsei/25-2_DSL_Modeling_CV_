#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, argparse
from pathlib import Path
import numpy as np
import torch

def set_deterministic(seed=1234, strict=True):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=(not strict))
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False

def main():
    ap = argparse.ArgumentParser(description="SDXL + IP-Adapter FaceID generation")
    ap.add_argument("--cache_root", default="./caches")
    ap.add_argument("--gender", required=True, choices=["female","male"])
    ap.add_argument("--top_idx", required=False, default="")
    ap.add_argument("--faceid",  required=False, default="")
    ap.add_argument("--out_dir", default="./outs")
    ap.add_argument("--width", type=int, default=896)
    ap.add_argument("--height", type=int, default=1152)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=6.0)
    ap.add_argument("--s_scale", type=float, default=0.65)
    ap.add_argument("--seeds", default="77,101,202,555")
    args = ap.parse_args()

    set_deterministic(1234, strict=True)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # FaceID 벡터 준비
    if args.faceid and Path(args.faceid).exists():
        faceid_vec = np.load(args.faceid).astype('float32')
    else:
        P = Path(args.cache_root)
        emb = np.load(P/f"embeddings_{args.gender}.npy").astype('float32')
        dbn = emb/(np.linalg.norm(emb,axis=1,keepdims=True)+1e-9)
        assert args.top_idx and Path(args.top_idx).exists(), "--top_idx or --faceid 필요"
        top_idx = np.load(args.top_idx).tolist()
        fid_mat = dbn[top_idx]
        faceid_vec = fid_mat.mean(0); faceid_vec = faceid_vec/(np.linalg.norm(faceid_vec)+1e-9)

    faceid = torch.from_numpy(faceid_vec).to(
        device=("cuda" if torch.cuda.is_available() else "cpu"),
        dtype=torch.float32
    ).unsqueeze(0)

    from diffusers import AutoencoderKL, StableDiffusionXLPipeline, DPMSolverMultistepScheduler
    from huggingface_hub import hf_hub_download
    from ip_adapter.ip_adapter_faceid import IPAdapterFaceIDXL

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        vae=vae, torch_dtype=dtype, add_watermarker=False
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.enable_vae_tiling()
    pipe.enable_model_cpu_offload()

    ckpt = hf_hub_download("h94/IP-Adapter-FaceID", filename="ip-adapter-faceid_sdxl.bin")
    ip_model = IPAdapterFaceIDXL(pipe, ckpt, device=("cuda" if torch.cuda.is_available() else "cpu"))

    if args.gender=="male":
        prompt = ("photograph of a handsome 20s Korean man, natural skin texture, "
                  "centered head-and-shoulders portrait, shoulders fully visible, soft light, sharp focus, studio background, 8k uhd")
    else:
        prompt = ("photograph of a beautiful 20s Korean woman, natural skin texture, "
                  "centered head-and-shoulders portrait, shoulders fully visible, soft light, sharp focus, studio background, 8k uhd")

    negative = ("extreme close-up, cropped face, macro, fisheye, distorted, deformed, ugly, blurry, bad anatomy, disfigured, plastic skin")

    device_for_gen = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else [77,101,202,555]

    for s in seeds:
        g = torch.Generator(device=device_for_gen).manual_seed(int(s))
        try:
            images = ip_model.generate(
                prompt=prompt, negative_prompt=negative,
                faceid_embeds=faceid, num_samples=1,
                guidance_scale=args.guidance, num_inference_steps=args.steps,
                width=args.width, height=args.height,
                scale=args.s_scale, generator=g
            )
        except TypeError:
            images = ip_model.generate(
                prompt=prompt, negative_prompt=negative,
                faceid_embeds=faceid, num_samples=1,
                guidance_scale=args.guidance, num_inference_steps=args.steps,
                width=args.width, height=args.height,
                scale=args.s_scale, seed=int(s)
            )
        img = images[0]
        out = Path(args.out_dir)/f"ideal_{args.gender}_sdxl_seed{s}.png"
        img.save(out); print("Saved:", out)

if __name__ == "__main__":
    main()
