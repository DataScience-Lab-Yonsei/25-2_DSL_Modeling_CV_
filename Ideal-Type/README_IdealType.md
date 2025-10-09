# 💘 Ideal-Type Personalization (A/B → Top-K → SDXL + IP-Adapter)

사용자의 **A/B 선택**만으로 얼굴 **취향을 학습**하고, 상위 K장의 임베딩을 **가중 평균**해 얻은 FaceID 벡터로 **이상형 이미지를 생성**하는 파이프라인입니다.

- 데이터 정제 & 임베딩 & 중복제거 → `dataset.py`
- A/B 이상형 월드컵(취향 학습) & Top-K 저장 → `ab_preference.py`
- SDXL + IP-Adapter FaceID 생성 → `generate.py`

모든 경로는 **상대경로** 기준(`./data`, `./cache`, `./outputs`)으로 동작합니다.

---

## 📁 디렉토리 구조

📁 project-root/
├─ dataset.py              # 임베딩 캐시 생성/증분 업데이트 + 중복 제거
├─ ab_preference.py        # 콘솔 A/B 월드컵 (PCA + Bradley–Terry + 능동 샘플링)
├─ generate.py             # SDXL + IP-Adapter FaceID 이미지 생성
├─ requirements.txt        # 의존성 고정(선택)
├─ data/
│  └─ AAF_20s_all_hq/keep/
│     ├─ female/           # 제출 시 이미지 배치
│     └─ male/
├─ cache/
│  ├─ embeddings/          # paths_.txt, embeddings_.npy, faiss_.index, meta_.json
│  └─ topk/                # top_idx_*.npy (A/B 결과)
└─ outputs/                # 생성 이미지(.png)


---

## ⚙️ 설치

> GPU가 없으면 `onnxruntime-gpu` 대신 `onnxruntime`를 설치하세요.  
> FAISS는 GPU 설치가 실패하면 CPU 버전으로 대체하면 됩니다.

```bash
# (선택) 가상환경
python -m venv .venv

# Windows
.\.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

# 기본 패키지
pip install --upgrade pip
pip install numpy==1.26.4 opencv-python-headless==4.10.0.84 tqdm==4.66.4
pip install insightface==0.7.3 onnxruntime-gpu==1.18.1
# 실패 시 CPU 대체:
# pip install onnxruntime==1.18.1

# FAISS (GPU 먼저 시도 → 실패하면 CPU)
pip install faiss-gpu==1.7.4
# 실패했다면:
# pip install faiss-cpu==1.8.0.post1

# 생성 파트
pip install diffusers==0.27.2 transformers==4.38.2 accelerate==0.27.2 safetensors
pip install huggingface_hub==0.20.3

# IP-Adapter (공식 GitHub)
pip install "git+[https://github.com/tencent-ailab/IP-Adapter.git](https://github.com/tencent-ailab/IP-Adapter.git)"
Note: ImportError: cannot import name 'cached_download' 에러가 나면 pip install huggingface_hub==0.20.3 로 고정 후 재실행하세요.

🚀 실행 순서
1) 데이터 준비 (상대경로 고정)
Bash

# 이미지 위치(예시)
# ./data/AAF_20s_all_hq/keep/female/ 폴더에 여성 이미지를,
# ./data/AAF_20s_all_hq/keep/male/ 폴더에 남성 이미지를 넣어주세요.
2) 임베딩 캐시 + 중복 제거
Bash

python dataset.py \
  --data_root ./data/AAF_20s_all_hq/keep \
  --cache_dir ./cache/embeddings \
  --save_faiss true \
  --tta_flip false \
  --dedupe_threshold 0.86 \
  --move_dups true
성공 시 ./cache/embeddings 아래에 다음 파일들이 생성됩니다:

paths_female.txt, embeddings_female.npy, faiss_cosine_female.index, meta_female.json

paths_male.txt, embeddings_male.npy, faiss_cosine_male.index, meta_male.json

3) A/B 월드컵(취향 학습) + Top-K 저장
Bash

# 내 성별을 지정하면 반대 성별이 대상 풀로 노출됩니다.
# 예) 내가 남성 → 대상(female)에서 A/B가 제시됨
python ab_preference.py \
  --cache_dir ./cache/embeddings \
  --my_gender male \
  --k 12 \
  --save_topk ./cache/topk/top_idx_male.npy
실행 후 ./cache/topk/top_idx_<my_gender>.npy 가 저장됩니다.

4) SDXL + IP-Adapter로 이상형 이미지 생성
Hugging Face 로그인이 필요합니다 (최초 1회):

Bash

huggingface-cli login
# [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) 에서 토큰 발급 후 입력
이상형 생성:

Bash

python generate.py \
  --session_gender male \
  --cache_dir ./cache/embeddings \
  --topk_path ./cache/topk/top_idx_male.npy \
  --k 12 \
  --width 896 --height 1152 \
  --steps 28 --cfg 6.0 --s_scale 0.65 \
  --seeds 77 101 202 555 \
  --outdir ./outputs
결과 이미지는 ./outputs/*.png 로 저장됩니다.

✅ 제출/재현 체크리스트
[ ] project-root에서 모든 커맨드를 실행했다.

[ ] ./data/AAF_20s_all_hq/keep/{female,male}에 이미지가 있다.

[ ] ./cache/embeddings 에 임베딩/FAISS/메타 파일이 생성되었다.

[ ] ./cache/topk/top_idx_*.npy 가 생성되었다.

[ ] huggingface-cli login 을 완료했다.

[ ] ./outputs 에 생성 결과가 저장되었다.

ℹ️ 참고
GPU 사용 시 onnxruntime-gpu==1.18.1은 CUDA 12.x 런타임을 기대합니다 (Colab 최신 이미지 OK).

로컬 CUDA 버전이 맞지 않으면 onnxruntime(CPU)로 전환하세요.

FAISS는 정확 검색(IndexFlatIP, cosine)으로 설정되어 있습니다.

Top-K FaceID는 가중(순위 반영) 평균이 기본입니다. 필요 시 generate.py에서 medoid로 변경 가능합니다.