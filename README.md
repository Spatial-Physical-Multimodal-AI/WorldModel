# MAI-WM

**Camera-conditioned video generation and memory-based autoregressive continuation with Wan2.1-T2V-1.3B.**

MAI-WM provides a two-stage research workflow for adapting a pretrained video diffusion model to camera-controlled world modeling. The repository includes raw-data preparation, resumable latent preprocessing, distributed training, checkpoint recovery, and camera-conditioned inference.

| Stage | Purpose | Default data and model window |
|---|---|---|
| **Stage 1: bidirectional camera adaptation** | Learn camera-conditioned flow matching with PRoPE | 77 video frames encoded into 20 latent frames |
| **Stage 2: causal camera memory** | Learn next-chunk prediction conditioned on selected historical context | Up to 20 historical latent frames plus 4 target latent frames, sampled from longer trajectories |

Stage 2 uses **Context-Complementary Memory (CCM)**: a bounded history bank that retrieves information not already represented by the current context. It reuses VAE latents and the Stage 1 generator without introducing an additional trainable memory encoder. Historical noise augmentation, short-prefix training, and paired history reconstruction support the transition to autoregressive generation.

**Scope.** The documented Stage 2 route is supervised flow matching with paired historical replay, not distribution-matching distillation. A longer generated sequence is not, by itself, evidence of stable long-term geometry or correct camera following. Native single-image Stage 2 I2V is not exposed by the current CLI.

## Contents

- [Repository layout](#repository-layout)
- [Environment setup](#environment-setup)
- [Pretrained model assets](#pretrained-model-assets)
- [Dataset acquisition and organization](#dataset-acquisition-and-organization)
- [Stage 1 preprocessing](#stage-1-preprocessing)
- [Stage 2 preprocessing](#stage-2-preprocessing)
- [Preprocessing controls and recovery](#preprocessing-controls-and-recovery)
- [Training](#training)
- [Stage 2 checkpoint recovery](#stage-2-checkpoint-recovery)
- [Inference](#inference)
- [Validation and troubleshooting](#validation-and-troubleshooting)
- [Additional documentation and upstream resources](#additional-documentation-and-upstream-resources)

## Repository layout

```text
MAI-WM/
|-- README.md
|-- requirements.txt
|-- Wan21/
|   |-- configs/                  # Stage-specific training/inference settings
|   |-- scripts/
|   |   |-- data_preprocessing/    # Extraction, LMDB builders, merging, and tests
|   |   |-- training/              # Training launchers and offline plotting
|   |   `-- inference/             # Stage 1 convenience launchers
|   |-- model/                    # Training objectives
|   |-- pipeline/                 # Generation pipelines
|   |-- wan/                      # Wan backbone, attention, text encoder, and VAE
|   |-- wan_trainer/              # Distributed training loops
|   |-- wan_utils/                # Dataset, camera, memory, and checkpoint utilities
|   |-- wan_train.py              # Python training entry point
|   `-- wan_inference.py          # Python inference entry point for both stages
|-- shared/                       # Shared algorithms and distributed utilities
|-- docs/
|-- data/
|   |-- raw/
|   `-- processed/
|-- checkpoints/
|   |-- pretrained/Wan2.1-T2V-1.3B/
|   |-- stage1/
|   `-- stage2/
|-- logs/
`-- outputs/
```

**Run the commands below from the repository root.** Shell launchers locate the root themselves; direct Python invocations require the working directory and `PYTHONPATH` shown below. Raw data, generated LMDBs, model weights, logs, and videos are not included in Git. Tracked `.gitkeep` files only preserve the storage layout.

## Environment setup

### Requirements

- Linux with Bash and a working NVIDIA driver compatible with the selected PyTorch CUDA build.
- NVIDIA GPUs supported by BF16, FlashAttention, and PyTorch FlexAttention. The reference training configuration uses **eight GPUs**.
- Conda or an equivalent Python environment manager.
- `git`, `curl`, a C/C++ toolchain, and a CUDA toolkit with `nvcc` when compiling FlashAttention from source.
- Sufficient CPU RAM and fast storage for video decoding, LMDB construction, checkpoint gathering, and dataset caching.

The following environment has been used for this project:

| Component | Reference version |
|---|---|
| Python | 3.12 |
| PyTorch / torchvision | 2.9.1 / 0.24.1 |
| PyTorch CUDA build | CUDA 12.8 |
| FlashAttention | 2.8.3.post2 |
| Triton | 3.5.1 |
| NumPy / LMDB | 2.2.6 / 2.2.0 |
| PyAV / Decord | 13.1.0 / 0.6.0 |
| GPU hardware used for validation | NVIDIA H200 |

These versions describe a reference environment, not a guarantee for every GPU, driver, or Python version. The memory requirements of the camera-memory workflow are higher than those of a minimal upstream Wan text-to-video example.

### Create the environment

```bash
conda create -n mai python=3.12 -y
conda activate mai

cd /path/to/MAI-WM
export PYTHONPATH="$PWD/Wan21:$PWD/shared${PYTHONPATH:+:$PYTHONPATH}"

pip install -r requirements.txt

# Install FlashAttention after PyTorch and the build dependencies are available.

pip install flash-attn --no-build-isolation
```

[requirements.txt](requirements.txt) already pins `torch==2.9.1`, `torchvision==0.24.1`, Triton, and NVIDIA CUDA runtime packages, so the default workflow does **not** require a separate PyTorch installation command. It is a Linux/NVIDIA environment snapshot, not a hardware-independent dependency set. A version pin such as `torch==2.9.1` does not itself select a CUDA wheel index; the package index and platform determine which build is installed. Check `torch.version.cuda` below. If a different build is needed, use the [official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/) and resolve the CUDA dependency pins consistently before installing FlashAttention.

### FlashAttention compatibility and reproducibility

**FlashAttention is not in the requirements file and must be installed separately.** The unpinned command above follows the upstream installation interface, but does not guarantee that the newest release supports every GPU or reproduces the reference environment.

- **GPU support is architecture-dependent.** The upstream FlashAttention-2 CUDA documentation lists Ampere, Ada, and Hopper GPUs, including A100, RTX 3090/4090, and H100. MAI-WM has been validated on H200. Turing GPUs such as T4/RTX 2080 do not satisfy this BF16/FlashAttention-2 setup; newer architectures must be checked against the selected release. Upstream kernel support also does not establish that the full MAI-WM workflow fits the card's memory.
- **Build compatibility is separate from GPU support.** A wheel or source build must match the Python, PyTorch, CUDA, and ABI requirements of the chosen release. Do not copy a compiled extension between incompatible environments.
- **`--no-build-isolation` uses the current environment's build dependencies**, including the installed PyTorch. It does not install a CUDA toolkit, resolve unsupported hardware, or guarantee binary compatibility. If a source build is required, install a compatible toolkit/compiler, make `nvcc` available, and set `CUDA_HOME` appropriately. The PyTorch CUDA runtime packages do not supply the full compiler toolchain.
- **Use a fixed version for reproducible experiments.** The validated FlashAttention version remains `2.8.3.post2`, as recorded in the reference table. For that environment, replace the unpinned command with the alternative below. Other builds require their own validation; record the resolved version and do not upgrade dependencies while resuming a full-state checkpoint.

```bash
# Alternative for reproducing the reference stack, not an additional install step:
MAX_JOBS=4 python -m pip install flash-attn==2.8.3.post2 --no-build-isolation
```

This setup documents the FlashAttention-2 API imported as `flash_attn`. FlashAttention-3/4 use separate installation/backend paths and are not required for this reference setup. Consult the [upstream installation and GPU support documentation](https://github.com/Dao-AILab/flash-attention#installation-and-features) for the selected release.

Check the resolved dependencies and imports before starting a job:

```bash
python -m pip check
nvidia-smi

python - <<'PY'
import torch
import torchvision
import flash_attn
import lmdb
import av
import decord
from torch.nn.attention.flex_attention import create_block_mask

print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
print("torchvision:", torchvision.__version__)
print("FlashAttention:", flash_attn.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Visible GPUs:", torch.cuda.device_count())
print("LMDB:", lmdb.__version__, "PyAV:", av.__version__)
PY
```

These checks verify dependencies and basic availability, not successful execution of every attention kernel. Validate a small representative forward/backward workload on the target GPU before a full run.

Activate this environment and restore `PYTHONPATH` in every new terminal. Avoid changing dependency versions or numerical settings while resuming an existing full-state training checkpoint.

### Storage and credentials

Dataset and model downloads can substantially exceed the space available in a system temporary directory or home partition. Place the Hugging Face cache on a suitable volume when necessary:

```bash
# Optional: replace this with an existing large-capacity storage location.
export HF_HOME=/path/to/large-volume/huggingface

# Required for gated/private resources, after accepting their access terms.
hf auth login
```

Use the authenticated CLI or a securely managed environment token. Do not place access tokens in configuration files, scripts, shell command arguments, or commits.

For capacity planning, retaining both source LMDBs and their merged Stage 2 copy can require **hundreds of GiB**; a previous full build used approximately 473 GiB for those three databases alone. Temporary rank shards, raw data, and checkpoints require additional space. A full eight-rank Stage 2 checkpoint is approximately **16.7 GiB** before EMA is active, so saving every 200 steps can accumulate substantial storage.

## Pretrained model assets

Download the original **Wan2.1-T2V-1.3B** assets:

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B \
  --local-dir checkpoints/pretrained/Wan2.1-T2V-1.3B
```

Keep the complete downloaded layout, including:

```text
checkpoints/pretrained/Wan2.1-T2V-1.3B/
|-- config.json
|-- diffusion_pytorch_model*.safetensors
|-- Wan2.1_VAE.pth
|-- models_t5_umt5-xxl-enc-bf16.pth
`-- google/umt5-xxl/
```

The model wrapper resolves this location relative to the repository. The preprocessing scripts can override `VAE_PATH`, but moving the full model directory elsewhere is not a supported shell-only override for all training/inference components.

A trained Stage 1 or Stage 2 `model.pt` contains generator weights; it **does not replace the pretrained text encoder, tokenizer, or VAE**. The default Stage 2 initialization path is `checkpoints/stage1/8000/model.pt`, a local convention rather than an included weight file. Set `STAGE1_CKPT` to the actual Stage 1 checkpoint you intend to use.

## Dataset acquisition and organization

The standard workflow combines:

| Dataset | Required assets | Official source |
|---|---|---|
| **Sekai-Game-Walking** | Paired MP4/NPZ files and a caption CSV | [Lixsp11/Sekai](https://huggingface.co/datasets/Lixsp11/Sekai), [dataset documentation](https://github.com/Lixsp11/sekai-codebase) |
| **DL3DV-10K** | Extracted scene images and `transforms.json` | [DL3DV/DL3DV-ALL-480P](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P), [official downloader](https://github.com/DL3DV-10K/Dataset) |

Read and accept the upstream dataset terms before downloading. DL3DV image-and-pose releases are gated. Dataset access does not automatically grant permission to redistribute source footage or derived artifacts; consult the [DL3DV terms](https://github.com/DL3DV-10K/Dataset/blob/main/License.md) and [Sekai license](https://github.com/Lixsp11/sekai-codebase/blob/main/LICENSE).

Record the upstream dataset revision and selection used for an experiment. The `hf download` commands also accept `--revision` for a pinned revision.

### Sekai-Game-Walking

Download **both** archive parts:

```bash
mkdir -p data/raw/Sekai data/raw/sekai-game-walking

hf download Lixsp11/Sekai \
  sekai-game-walking.zip.part_aa \
  sekai-game-walking.zip.part_ab \
  --repo-type dataset \
  --local-dir data/raw/Sekai
```

Download the annotation CSV separately into the location expected by the preprocessing launchers:

```bash
hf download Lixsp11/Sekai \
  train/sekai-game-walking.csv \
  --repo-type dataset \
  --local-dir data/raw/sekai-game-walking
```

Extract using the repository's split-archive reader:

```bash
python Wan21/scripts/data_preprocessing/extract_sekai.py \
  --data_root data/raw/Sekai \
  --output_dir data/raw/sekai-game-walking \
  --max_videos 0 \
  --skip_existing
```

This reads the byte-split ZIP directly, without first writing another concatenated archive. It extracts paired MP4/NPZ files to the output directory. Existing files are reused only if their sizes and CRCs match the archive. A complete `sekai-game-walking.zip` is also accepted.

Expected layout:

```text
data/raw/
|-- Sekai/
|   |-- sekai-game-walking.zip.part_aa
|   `-- sekai-game-walking.zip.part_ab
`-- sekai-game-walking/
    |-- <video_id>.mp4
    |-- <video_id>.npz
    |-- ...
    `-- train/
        `-- sekai-game-walking.csv
```

Important input requirements:

- MP4 and NPZ files must share the same basename and be **direct children** of `SEKAI_DIR`; an extra nested extraction directory will not be discovered.
- The CSV uses `videoFile` and `caption`. Caption lookup matches the basename of each video.
- Camera NPZ files must contain `intrinsic` with shape `(3,3)` and `extrinsic` with shape `(T,4,4)`, aligned with the source video frames.
- The dataset uses normalized intrinsics and OpenCV world-to-camera extrinsics. Do not invert these files merely because another dataset uses camera-to-world poses.
- `SEKAI_CSV` defaults to `$SEKAI_DIR/train/sekai-game-walking.csv`. A nonexistent configured CSV is an error. Set `SEKAI_CSV=""` only when intentionally using the generic fallback caption instead of per-video annotations.

### DL3DV-10K

Use the **480P images-and-poses release**, not only the original MP4 videos or an evaluation/sample subset. The official release ID is `DL3DV/DL3DV-ALL-480P`; the scene reader requires decoded images and their camera metadata.

After requesting access to that release and running `hf auth login`, obtain the upstream downloader:

```bash
mkdir -p data/raw/DL3DV

curl --fail --location \
  https://raw.githubusercontent.com/DL3DV-10K/Dataset/main/scripts/download.py \
  --output data/raw/DL3DV/download.py

python data/raw/DL3DV/download.py --help
```

Review the downloaded upstream script and record its revision or checksum for reproducibility. It is an external acquisition tool, not part of MAI-WM's preprocessing implementation.

Download and extract one partition:

```bash
python data/raw/DL3DV/download.py \
  --odir data/raw/DL3DV/DL3DV-10K \
  --subset 1K \
  --resolution 480P \
  --file_type images+poses
```

For the full release, repeat for all published partitions. At the time of this documentation, the official downloader and release include `1K` through `11K`:

```bash
for subset in 1K 2K 3K 4K 5K 6K 7K 8K 9K 10K 11K; do
  python data/raw/DL3DV/download.py \
    --odir data/raw/DL3DV/DL3DV-10K \
    --subset "$subset" \
    --resolution 480P \
    --file_type images+poses
done
```

The upstream tool downloads per-scene archives and extracts them. Its existing-directory shortcut is **not** an integrity check: compare the downloaded inventory with the requested partitions and investigate failed or interrupted extractions before encoding.

Expected layout:

```text
data/raw/DL3DV/DL3DV-10K/
|-- 1K/
|   `-- <scene_id>/
|       |-- transforms.json
|       `-- images_8/
|           |-- frame_00001.png
|           `-- ...
|-- 2K/
`-- ...
```

MAI-WM recursively discovers `transforms.json` below `DL3DV_DIR`, so partition/scene nesting is supported. For each scene:

- `images_8/` is preferred; `images/` is the fallback. The suffix refers to downsampling, not a limit of eight images.
- Each `frames[].file_path` entry must resolve, by basename, to an image in the selected image directory.
- Required camera fields include `w`, `h`, `fl_x`, `fl_y`, `cx`, `cy`, and per-frame `transform_matrix`.
- DL3DV's OpenGL camera-to-world matrices are converted to the OpenCV world-to-camera convention by the builder.
- The current builder assigns a generic scene caption. It does not generate per-scene semantic captions automatically.

For this image-sequence input route, MAI-WM does **not** assume a reliable source FPS. Stage 2 marks these records as `ordered_images`; they contribute geometric/shorter-context supervision rather than serving as certified 30-second video trajectories.

### Input integrity policy

Missing images, truncated videos, invalid cameras, and insufficiently long sources are reported with `[skip] <source>: <reason>`. Short but otherwise valid scenes are not necessarily corrupt: Stage 1 requires at least 77 source frames, while the default Stage 2 replay budget requires at least 32 latents, corresponding to 125 video frames.

Do not repair continuity by repeating frames, dropping a damaged middle frame, inventing camera poses, or concatenating unrelated clips. Re-download a recoverable source, or quarantine the affected scene **outside** the configured input root. Archive CRC validation alone cannot certify decoded image content or camera validity.

## Stage 1 preprocessing

Entry point: [run_stage1_preprocessing.sh](Wan21/scripts/data_preprocessing/run_stage1_preprocessing.sh).

After the datasets and VAE are available, run on allocated GPUs:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
mkdir -p logs/preprocessing
PREPROCESS_RUN="$(date -u +%Y%m%d_%H%M%S)"
set -o pipefail

bash Wan21/scripts/data_preprocessing/run_stage1_preprocessing.sh \
  2>&1 | tee "logs/preprocessing/stage1_${PREPROCESS_RUN}.log"
```

Defaults:

- Eight encoding processes, all available Sekai and DL3DV sources.
- One 77-frame clip per video/scene, resized to **480 x 832**.
- VAE output shape **`(20,16,60,104)`** per record, stored as FP16.
- Per-source databases are built and then merged into the Stage 1 combined database.

```text
data/processed/stage1/
|-- sekai/data/data.mdb
|-- dl3dv/data/data.mdb
`-- combined/data/data.mdb
```

The Sekai short-clip builder samples source frames; Stage 1 does not store the Stage 2 fixed-FPS temporal contract. Do not infer a uniform physical duration for all raw sources from the number 77 alone.

The underlying builders are [build_sekai_lmdb.py](Wan21/scripts/data_preprocessing/build_sekai_lmdb.py) and [build_dl3dv_lmdb.py](Wan21/scripts/data_preprocessing/build_dl3dv_lmdb.py).

## Stage 2 preprocessing

Entry point: [run_stage2_preprocessing.sh](Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh).

**Stage 2 is built from raw sources, not by expanding the Stage 1 LMDB.** It can be prepared independently of Stage 1 preprocessing. Stage 1 generator weights are required later for Stage 2 training, not for latent preprocessing.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
mkdir -p logs/preprocessing
PREPROCESS_RUN="$(date -u +%Y%m%d_%H%M%S)"
set -o pipefail

bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh \
  2>&1 | tee "logs/preprocessing/stage2_${PREPROCESS_RUN}.log"
```

The script derives the temporal and spatial contract from [causal_camera_memory.yaml](Wan21/configs/causal_camera_memory.yaml):

| Setting | Default |
|---|---|
| Encoded resolution | 480 x 832 |
| Target FPS for video sources | 16 |
| Maximum trajectory window | 493 video frames / 124 latents |
| Minimum usable trajectory | 32 latents |
| Training horizon schedule | 32, 64, 124 latents |

Long Sekai sources are split into contiguous, camera-aligned windows using their real source FPS. DL3DV is processed in image order without synthesizing a video timebase. No record joins different source videos or scenes.

The VAE encoder keeps the full video window on CPU and transfers temporal chunks to GPU while preserving its causal feature cache. Encoding uses FP32 computation and writes FP16 latent records. Stage 2's status synchronization uses CPU Gloo; the single-node launcher defaults to `GLOO_SOCKET_IFNAME=lo`.

```text
data/processed/stage2/
|-- sekai/data/data.mdb
|-- dl3dv/data/data.mdb
`-- combined/data/data.mdb
```

The Stage 2 builder is [build_long_lmdb.py](Wan21/scripts/data_preprocessing/build_long_lmdb.py). The merged output is checked against all configured curriculum horizons before publication.

### Validate the prepared Stage 2 database

Run the standalone CPU validator before training on newly prepared or externally supplied data:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
python -m wan_utils.stage2_data \
  --data_path data/processed/stage2/combined/data \
  --training_config Wan21/configs/causal_camera_memory.yaml \
  --check_records
```

`--check_records` additionally checks latent payloads for non-finite values. This is a full data scan and can be I/O-intensive; schedule it accordingly. The output reports full-horizon and auxiliary pools separately. A valid schema and nonempty pools do not certify dataset diversity or generation quality.

The shipped Stage 2 training configuration has **`data_prevalidated: true`**. Training startup therefore reads shapes, lengths, and timing metadata without repeating the full payload scan. Use this setting only for validated, unchanged databases. For new data, validate first or select `data_prevalidated: false` in a separate experiment configuration.

### Process sources separately

For Stage 2, DL3DV can be encoded as an auxiliary source without touching the current combined database:

```bash
DATASETS=dl3dv \
  bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

Once both source databases are ready, merge them without re-encoding:

```bash
BUILD_DATA=0 DATASETS="sekai dl3dv" \
  bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

Stage 1 also supports dataset selection and `BUILD_DATA=0`. Keep `OUTPUT_ROOT` consistent between source construction and merging.

## Preprocessing controls and recovery

Both preprocessing launchers support `--help`. Common overrides are:

| Variable | Default / meaning |
|---|---|
| `NUM_GPUS` | `8`; must match the intended visible GPU count |
| `CUDA_VISIBLE_DEVICES` | `0,1,2,3,4,5,6,7`; an explicitly supplied value is preserved |
| `DATASETS` | `"sekai dl3dv"` |
| `SEKAI_DIR` | `data/raw/sekai-game-walking` |
| `SEKAI_CSV` | `$SEKAI_DIR/train/sekai-game-walking.csv`; explicit empty string disables CSV use |
| `DL3DV_DIR` | `data/raw/DL3DV` |
| `VAE_PATH` | `checkpoints/pretrained/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth` |
| `OUTPUT_ROOT` | `data/processed/stage1` or `data/processed/stage2` |
| `MAX_VIDEOS`, `MAX_SCENES` | `0` means all discovered sources |
| `BUILD_DATA` | `1`; set `0` to merge existing source databases |
| `EXTRACT_SEKAI` | `0`; set `1` to extract/verify Sekai before encoding |
| `SEKAI_ARCHIVE_ROOT` | `data/raw/Sekai`, used with `EXTRACT_SEKAI=1` |
| `RESUME` | `1`: start if absent, resume if interrupted, reuse a matching completed source |
| `MASTER_PORT` | Stage 1: `29501`; Stage 2: `29502` |

Stage 1 additionally exposes `FRAMES_PER_CLIP`, `CLIPS_PER_VIDEO`, `CLIPS_PER_SCENE`, `CLIP_STRIDE`, `TARGET_H`, and `TARGET_W`. Stage 2 exposes `CONFIG_PATH`, `TARGET_FPS`, `TARGET_FRAMES`, `MIN_LATENTS`, `TARGET_H`, and `TARGET_W`; explicit values must remain compatible with the training configuration.

For a small preprocessing check, use a **separate** output root:

```bash
CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 DATASETS=sekai MAX_VIDEOS=2 \
OUTPUT_ROOT=data/processed/stage2_smoke \
  bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

This still requires valid sources covering the configured horizons. It is a startup/data-path test, not a training-quality benchmark. Never write a limited subset into the production output root.

### Resume an interrupted preprocessing run

Re-run the same command with the same configuration; `RESUME=1` is already the default. Per-rank checkpoint transactions record committed rows and source-job progress. Completed compatible sources can be reused without reloading the VAE.

**Preprocessing resume is not training resume.** Use `RESUME` for LMDB construction and `RESUME_FROM` for Stage 2 model training.

Recovery validates inputs, code, parameters, process layout, and environment. Keep the source data, model assets, GPU/process count, and sampling configuration unchanged. A mismatch is an explicit error, not permission to overwrite old results.

To intentionally rebuild a selected dataset, `RESUME=0` discards its rank preprocessing checkpoints and restarts encoding. Use a new `OUTPUT_ROOT` when old results must remain available. **Do not rebuild, merge, or replace a database while training is reading it.** Published source and combined databases are replaced only after the corresponding new build/merge succeeds.

Preprocessing enables deterministic algorithms and binds the numerical environment to the resume contract. It checks logical record equivalence, not byte-for-byte equality of LMDB's internal page layout. This does not imply unconditional reproducibility across different GPUs, drivers, or library versions.

## Training

Both stages use [wan_train.py](Wan21/wan_train.py), which dispatches to the trainer selected in the YAML configuration. Launch jobs only on allocated GPUs; the supplied project training scripts do not wait for idle GPUs or stop competing jobs.

| Parameter | Stage 1 | Stage 2 |
|---|---|---|
| Configuration | [bidirectional_camera_v2.yaml](Wan21/configs/bidirectional_camera_v2.yaml) | [causal_camera_memory.yaml](Wan21/configs/causal_camera_memory.yaml) |
| Default GPU count | 8 | 8 |
| Per-rank batch | 2 | 1 |
| Gradient accumulation | 1 | 2 |
| Effective batch | 16 | 16 |
| Learning rate | `2e-6` | `2e-6` |
| Optimizer | AdamW, betas `(0,0.999)`, weight decay `0.01` | Same |
| Precision | BF16 model computation | BF16 model computation |
| Periodic checkpoint interval | 1000 optimizer steps | 200 optimizer steps |
| Saved training state | Generator weights; EMA if active | Generator, optimizer, per-rank RNG/data state; EMA if active |

The EMA start threshold in the supplied configurations is `2000000000`; EMA is not active in ordinary runs with these defaults.

### Stage 1: train a bidirectional camera model

For a credential-free launch with explicit experiment directories:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WANDB_MODE=offline
export NCCL_DEBUG=WARN
STAGE1_RUN="stage1_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "checkpoints/stage1/$STAGE1_RUN" "logs/stage1/$STAGE1_RUN"
set -o pipefail

torchrun --standalone --nproc_per_node=8 \
  Wan21/wan_train.py \
  --config_path Wan21/configs/bidirectional_camera_v2.yaml \
  --logdir "checkpoints/stage1/$STAGE1_RUN" \
  --wandb-save-dir "logs/stage1/$STAGE1_RUN" \
  --disable-wandb \
  --no_visualize \
  --sp_size 1 \
  2>&1 | tee "logs/stage1/$STAGE1_RUN/console.log"
```

The convenience entry point is also available:

```bash
bash Wan21/scripts/training/run_stage1_bidirectional_camera_v2.sh
```

That wrapper defaults to `checkpoints/stage1` and `logs/stage1`, and calls Stage 1 with W&B enabled in offline mode. The trainer still calls `wandb.login` with configuration fields. Use the direct command above with `--disable-wandb` when no W&B credentials are configured. Do not commit real W&B keys.

Stage 1 operational details:

- The wrapper supports `CHECKPOINT_DIR`, `LOG_DIR`, `NUM_GPUS_PER_NODE`, and distributed rendezvous environment variables. It fixes the Stage 1 config path and **does not forward extra CLI arguments**.
- Use the direct Python entry point for a custom config or additional supported flags.
- The current Stage 1 loop has no built-in optimizer-step limit. `--max_steps` is a Stage 2 option and is rejected for Stage 1.
- Checkpoints are written as `CHECKPOINT_DIR/checkpoint_model_001000/model.pt`, then `002000`, etc. Always use a new directory for a new Stage 1 experiment.
- Stage 1 does not provide Stage 2's full-state resume contract. Loading generator weights is not equivalent to restoring optimizer momentum, RNG, and data position.

After obtaining a completed Stage 1 checkpoint, set its actual path. For example, if the run above has reached step 8000:

```bash
STAGE1_CKPT="checkpoints/stage1/$STAGE1_RUN/checkpoint_model_008000/model.pt"
```

If using an existing checkpoint, set `STAGE1_CKPT` to that file instead; Stage 1 preprocessing and training need not be repeated just to initialize Stage 2.

### Stage 2: train the causal camera-memory model

Stage 2 requires the validated Stage 2 combined LMDB and a compatible camera-conditioned Stage 1 generator:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
STAGE2_RUN="stage2_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "logs/stage2/$STAGE2_RUN"
set -o pipefail

RESUME_FROM=none \
STAGE1_CKPT="$STAGE1_CKPT" \
CHECKPOINT_DIR="checkpoints/stage2/$STAGE2_RUN" \
LOG_DIR="logs/stage2/$STAGE2_RUN" \
  bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh \
  2>&1 | tee "logs/stage2/$STAGE2_RUN/console.log"
```

This starts a **new Stage 2 experiment**. If unset, `STAGE1_CKPT` follows `generator_ckpt` in the configuration. Initialization is strict: incompatible camera-model weights cause an error rather than falling back to random or base-model parameters.

The Stage 2 wrapper forwards extra arguments. Append `--max_steps 12000` for a finite cumulative optimizer-step budget, `--disable-wandb` to disable W&B, or `--no_save` only for disposable tests. Without a limit, the default `max_steps: 0` runs indefinitely.

The default effective batch is:

```text
batch_size x data_parallel_ranks x grad_accum_steps = 1 x 8 x 2 = 16
```

The entry point checks it against `total_batch_size`. For fewer GPUs in a **new** experiment, use a separate configuration with matching batch/accumulation settings, and pass it via `CONFIG_PATH`. Stage 2 requires `sp_size=1`; do not change rank count or sharding layout when fully resuming a checkpoint.

The training wrappers use `WORLD_SIZE` as the number of nodes before invoking `torchrun`; inside worker processes, PyTorch defines `WORLD_SIZE` as the total rank count. The documented examples are single-node. Do not reuse a worker process's distributed environment when manually launching a new job.

### Stage 2 curriculum and replay

| Completed optimizer steps before the next update | Maximum source horizon | Equivalent duration for fixed-FPS video |
|---|---|---|
| 0-999 | 32 latents | 7.8125 s |
| 1000-2999 | 64 latents | 15.8125 s |
| 3000 onward | 124 latents | 30.8125 s |

The horizon controls the source trajectory range from which a target block is sampled. **It is not the number of frames generated or supervised in one optimizer step.** A normal model window contains 20 selected history latents and 4 target latents; the loss applies to the target block.

When both pools are available, sampling alternates between full-horizon and auxiliary sources. The final full-horizon pool requires real fixed-FPS video; ordered-image sequences and shorter trajectories remain auxiliary rather than being padded or relabeled as long videos.

The default recipe also uses:

- 15% short-prefix bootstrap cases to cover generation startup.
- Two historical blocks reconstructed from their real, lightly noised latents, with `replay_start_sigma=0.2` and four denoising steps per block.
- A replay probability ramp beginning after step 1000, reaching conditional probability 0.25 over 2000 steps; bootstrap cases do not use replay.
- No CFG during paired replay. Deployment still uses the configured multi-step sampler and CFG.

These mechanisms do not make the training process fully on-policy. See the [Stage 2 design document](docs/stage2_design.md) for the memory selection and attention contract.

## Stage 2 checkpoint recovery

**Fresh training is the default.** Neither reusing a log path nor rerunning the default command implicitly selects an old experiment. To resume, set `RESUME_FROM` explicitly.

The following example resumes the experiment created above while writing a new log directory:

```bash
RESUME_LOG="resume_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "logs/stage2/$RESUME_LOG"
set -o pipefail

RESUME_FROM="checkpoints/stage2/$STAGE2_RUN" \
STAGE1_CKPT="$STAGE1_CKPT" \
LOG_DIR="logs/stage2/$RESUME_LOG" \
  bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh \
  2>&1 | tee "logs/stage2/$RESUME_LOG/console.log"
```

Set `STAGE2_RUN` and `STAGE1_CKPT` to the original experiment and initialization paths if using a new terminal.

Recovery behavior:

- An experiment directory selects its latest complete checkpoint. A specific checkpoint directory pins that saved step. Its `model.pt` path is also accepted, but the complete surrounding state directory is still required.
- Future checkpoints automatically stay in the selected checkpoint's **original experiment directory**. A separate `CHECKPOINT_DIR` is unnecessary for resumption.
- Step numbering is cumulative. Resuming `checkpoint_model_011000` starts the next update at **11001**; with the default interval, the next periodic save is **`checkpoint_model_011200`**.
- `--max_steps` is a total step limit, not an additional-step count.
- Missing or invalid explicit resume selections fail. The unsupported value `auto` does not enable a global experiment search.
- Existing checkpoint directories are never overwritten. Selecting an older checkpoint when later saves already exist can eventually encounter a naming collision; normally select the experiment's latest complete state.

A complete eight-rank snapshot contains:

```text
checkpoint_model_011000/
|-- model.pt
|-- rank_00000.pt
|-- ...
|-- rank_00007.pt
`-- training_state.json
```

`model.pt` holds the generator, step, configuration, and full EMA weights when active. Rank files hold local AdamW state, RNG state, committed data position, prefetched batch information, worker RNG state, and local EMA state when active. The completion marker binds file sizes/checksums and the training contract.

Snapshots are staged in hidden `.incomplete` directories and atomically published after successful completion. Only the last fully published optimizer step is recoverable; work after that point is repeated. The code does not attempt unsafe distributed checkpoint writes from an arbitrary signal handler.

Full recovery requires compatible code, data identities, software, numerical settings, and rank/shard topology. Merely moving files to another machine does not waive these checks. Checkpoint files receive full SHA256 verification; the large training LMDB is identified using metadata and boundary/index hashes, not a full payload rehash at every launch.

**Numerical reproducibility:** model, optimizer, RNG, and data recovery do not make every CUDA kernel deterministic. Production training retains BF16/TF32 behavior and does not force deterministic algorithms. Restarts can exhibit small numerical differences, and later updates can amplify them. Do not interpret full-state recovery as an unconditional cross-environment or bitwise-equality guarantee.

## Inference

Both stages use [Wan21/wan_inference.py](Wan21/wan_inference.py). Supply a checkpoint, a UTF-8 text file with one nonempty prompt per line, and a camera trajectory.

Output names use a prefix of the prompt and trajectory. Use distinct output directories for checkpoint comparisons and avoid path separators in prompt text. The provided [demo prompts](Wan21/prompts/demos.txt) can be used for an initial test.

### Stage 1: short bidirectional generation

Use the Stage 1 weight path selected above:

```bash
CUDA_VISIBLE_DEVICES=0 \
python Wan21/wan_inference.py \
  --config_path Wan21/configs/bidirectional_camera_v2.yaml \
  --checkpoint_path "$STAGE1_CKPT" \
  --data_path Wan21/prompts/demos.txt \
  --output_folder outputs/stage1_example \
  --num_output_frames 20 \
  --trajectory 'w*19' \
  --intrinsics '0.5,0.8888889,0.5,0.5' \
  --seed 0 \
  --sp_size 1
```

This requests 20 latent frames, decoded into 77 video frames. The current bidirectional pipeline uses 50 UniPC sampling steps.

The alternative [Stage 1 inference shell](Wan21/scripts/inference/run_infer_bidirectional_camera.sh) supports `CHECKPOINT_PATH`, `CONFIG_PATH`, `DATA_PATH`, `OUTPUT_FOLDER`, `TRAJECTORY`, and `TRAJECTORY_PATH`. Its default checkpoint is `checkpoints/stage1/model.pt`; set `CHECKPOINT_PATH` to a real saved file. Use the Python command for explicit frame count, seed, and intrinsics.

### Stage 2: autoregressive camera-memory generation

Select an actual completed Stage 2 model file:

```bash
STAGE2_CKPT="checkpoints/stage2/$STAGE2_RUN/checkpoint_model_001000/model.pt"

CUDA_VISIBLE_DEVICES=0 \
python Wan21/wan_inference.py \
  --config_path Wan21/configs/causal_camera_memory.yaml \
  --checkpoint_path "$STAGE2_CKPT" \
  --data_path Wan21/prompts/demos.txt \
  --output_folder outputs/stage2_example \
  --num_output_frames 124 \
  --trajectory 'w*123' \
  --intrinsics '0.5,0.8888889,0.5,0.5' \
  --seed 0 \
  --sp_size 1
```

Choose the checkpoint according to the experiment being evaluated; an early checkpoint has not necessarily learned the later curriculum. Stage 2 currently uses 30 denoising steps per block, CFG scale 8, and clean generated history (`inference_memory_sigma=0`). The solver state and CFG arithmetic are FP32; network inputs use model precision.

The pipeline maintains the memory bank and VAE temporal cache across blocks. It writes an MP4 and a same-name JSON with the prompt, checkpoint, seed, sampling parameters, frame count, camera inputs, and selected memory indices. Preserve that JSON when reporting results.

### Frame counts and camera controls

`--num_output_frames` means **latent frames**, not encoded MP4 frames:

```text
video_frames = 4 x latent_frames - 3
duration_seconds = video_frames / video_fps
```

Stage 2 requires a positive multiple of four latent frames:

| Latent frames | Output video frames | Duration at 16 FPS |
|---:|---:|---:|
| 20 | 77 | 4.8125 s |
| 84 | 333 | 20.8125 s |
| 124 | 493 | 30.8125 s |
| 244 | 973 | 60.8125 s |

The CLI does not automatically trim to an exact requested duration. For an exact 20-second deliverable, generate 84 latents and explicitly retain the first 320 output video frames at 16 FPS. Record that postprocessing; do not mislabel 333 frames as exactly 20 seconds.

The [trajectory parser](Wan21/wan_utils/camera_trajectory.py) supports:

| Token | Motion |
|---|---|
| `w`, `s` | Forward, backward |
| `a`, `d` | Left, right translation |
| `u`, `dn` | Up, down |
| `j`, `l` | Left, right yaw |
| `i`, `k` | Pitch up, pitch down |

Segments use `token*count`, separated by commas. The parser includes one initial identity pose, so:

```text
number_of_poses = 1 + sum(segment_counts)
```

For example, `'w*9,j*10'` supplies 20 poses. Counts represent latent-frame transitions, not seconds. Translation increments are 0.08 in parser units; rotation increments are 9 degrees. Model-window normalization applies afterward, so these are not a calibrated physical-speed controller.

Use `--trajectory_path` for a text file containing one trajectory string per prompt. Camera pose count must match the latent-frame count. Intrinsics are normalized `[fx,fy,cx,cy]`; the values in the examples are not universal calibration for every dataset.

### Inference with recorded camera poses

For a Sekai-format NPZ, use the following in place of `--trajectory`:

```text
--trajectory_npz data/raw/sekai-game-walking/<video_id>.npz
```

Stage 2 takes source FPS from the paired MP4 and samples camera frames on the preprocessing time grid. If there is no paired MP4, specify `--trajectory_source_fps` explicitly. `--trajectory_start_frame` chooses a source-frame offset. Without an explicit `--intrinsics`, the NPZ's intrinsics are used.

Insufficient camera coverage is an error; trajectories are not repeated to fill a longer output. Per-window camera normalization aligns the first camera and applies one shared translation scale without using future, unselected poses.

### Inference limitations

- Stage 2 supports `sp_size=1`; multiple independent GPU processes can evaluate separate samples, but that does not accelerate a single video through sequence parallelism.
- The Stage 2 CLI rejects single-image `--i2v`. The Python [CameraMemoryInferencePipeline](Wan21/pipeline/camera_memory_inference.py) supports an existing latent seed prefix only when it is aligned to whole prediction blocks.
- Stage 2 `--use_ema` requires a checkpoint that actually contains EMA weights. The supplied training defaults do not activate EMA at ordinary training steps.
- Stage 1 inference prefers `generator_ema` if present, otherwise `generator`; Stage 2 uses the explicitly selected weight role with strict checkpoint loading.
- Extending inference beyond the trained horizon is an extrapolation experiment, not a guarantee of stable world geometry.
- The bounded retrieval bank does not bound every allocation: model activations, full control trajectories, and retained output pixels/latents also consume memory. Benchmark the complete deployment path on the intended hardware.

## Validation and troubleshooting

### Regression tests

Run CPU regressions in the configured environment:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m unittest discover \
  -s Wan21/scripts/data_preprocessing/tests \
  -p 'test_*.py' -v
```

GPU integration tests are opt-in; inspect their documented environment switches before enabling them. Do not run them on GPUs allocated to another job. Engineering tests for shapes, finite gradients, checkpoint recovery, and data ordering do not certify long-video visual quality.

For checkpoint comparisons, keep prompt, camera trajectory, seed, resolution, sampler, CFG, and weight role fixed. Assess action following and revisits as well as appearance: a frozen or weakly moving video can have low frame differences without being a successful world-model rollout.

### Common issues

| Symptom | Check / action |
|---|---|
| Hugging Face download returns 401/403 | Accept the upstream access terms using the authenticated account and run `hf auth login`; do not bypass dataset gating |
| No Sekai samples discovered | MP4/NPZ pairs must be direct children of `SEKAI_DIR` |
| Caption CSV missing | Download `train/sekai-game-walking.csv` separately or explicitly opt out with `SEKAI_CSV=""` |
| DL3DV source is not discovered | Verify extracted `transforms.json` files exist; a directory or archive alone is not a scene |
| `[skip]` reports corrupt images/cameras | Re-download or quarantine the complete affected source; do not repair alignment by deleting individual frames |
| Stage 2 curriculum coverage fails | Check the minimum lengths and fixed-FPS full-horizon pool; DL3DV ordered images alone do not establish the final timed-video curriculum |
| Stage 2 prints `payload checks skipped` | `data_prevalidated: true` is active; this is not a new integrity certificate |
| Resume reports a contract mismatch | Restore the original code, environment, data identities, configuration, and process layout; do not edit completion metadata to bypass validation |
| Resume refuses an existing save directory | A later same-step checkpoint already exists; select the latest complete experiment state rather than overwriting it |
| CUDA out of memory despite low utilization | Inspect both memory use and compute processes with `nvidia-smi`; low utilization is not proof that a GPU is available |
| `ModuleNotFoundError` for `wan_utils`, `algorithms`, or `sp` | Activate the environment, enter the root, and set both `Wan21` and `shared` in `PYTHONPATH` |
| Stage 1 W&B credential error | Use the documented direct launcher with `--disable-wandb`; the Stage 1 wrapper does not forward that flag |

The project launchers do not implement a cluster scheduler. Machine-specific GPU watchers and signal-audit wrappers used in a deployment are external operational tools, not a prerequisite or a portable part of this code release.

## Additional documentation and upstream resources

- [Stage 2 design](docs/stage2_design.md): memory, supervision, and inference contracts (Chinese).
- [Stage 2 operational guide](docs/stage2_launch_guide.md): detailed recovery and deployment notes, including machine-specific examples (Chinese).
- [Wan2.1](https://github.com/Wan-Video/Wan2.1) and [Wan2.1-T2V-1.3B weights](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).
- [DL3DV-10K](https://github.com/DL3DV-10K/Dataset) and the [480P images-and-poses release](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P).
- [Sekai](https://github.com/Lixsp11/sekai-codebase) and [Sekai dataset files](https://huggingface.co/datasets/Lixsp11/Sekai).
- [HY-WorldPlay](https://github.com/Tencent-Hunyuan/HY-WorldPlay), a related reference for camera-controlled autoregressive world modeling; MAI-WM is not a reproduction of its complete training pipeline.

The modified Wan implementation retains its upstream attribution in [Wan21/wan/README.md](Wan21/wan/README.md). Preserve third-party notices and review the original code, model, and dataset terms before distributing a derived release. Raw datasets and pretrained assets are intentionally not redistributed by this repository.
