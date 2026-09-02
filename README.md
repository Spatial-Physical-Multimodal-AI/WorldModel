# MAI-WM — 相机条件世界模型（Stage 1 双向 + Stage 2 因果长时域记忆）

本仓库是 minWM 相机条件世界模型流水线的自包含副本，包含两阶段训练：

- **Stage 1**：双向（non-causal）流匹配 SFT（20 隐变量帧，PRoPE 相机条件）。
- **Stage 2**：因果长时域世界模型（240 隐变量帧 / 60 s，HY-WorldPlay 风格
  FOV + 时间双召回记忆）。设计详见 [`docs/stage2_design.md`](docs/stage2_design.md)。

原项目（`/home/lmy/lmy/minwm/minwm`）未做任何改动。

模型为 **Wan 2.1 T2V 1.3B** 扩散模型，训练数据为两个带相机姿态的合成视频数据集。
Stage 1 对**全量源数据**各切 1 个 77 帧（~2.5 s）短片段（20 隐变量帧），实际样本数为
**1,598 + 9,639 = 11,236**（LMDB 42 GB）：

| 数据集 | 源数据量 | Stage 1 采样 | 分辨率 | 相机表示 |
|--------|--------|-------------|--------|----------|
| sekai-game-walking | 1,618 片段（60 s @ 30 fps） | 每片段 1 个 77 帧 clip → 1,598 样本 | 384×640 | `.npz`（w2c） |
| DL3DV-10K | 9,676 场景（`1K/`…`10K/`） | 每场景 1 个 77 帧 clip → 9,639 样本 | 480×853 | `transforms.json`（c2w） |

> 说明：Stage 1 是 20 隐变量帧的双向模型，只需 ~2.5 s 的短片段，故每个源视频/场景只切
> 1 个 clip（`clips_per_video=1` / `clips_per_scene=1`）。Stage 2 则存**整条轨迹**（240
> 隐变量帧 / 60 s），故其 LMDB 会显著更大、构建更久。

---

## 1. 数据集布局（Dataset layout）

### sekai-game-walking

```
/home/lmy/lmy/datasets/sekai-game-walking/
├── train/                      # sekai-game-walking.csv（caption 清单）
├── extracted/sekai-game-walking/  # 1,618 个片段（.mp4 + .npz）
│   ├── <stem>.mp4              # 1800 帧 @ 30 fps（60 s）
│   └── <stem>.npz              # dict: "intrinsic" (3,3), "extrinsic" (T,4,4) w2c
└── extracted/                  # 可选：抽帧结果
```

### DL3DV-10K

```
/home/lmy/lmy/datasets/DL3DV/{1K,2K,...,10K}/   # 9,676 个场景，构建脚本递归扫描
└── <scene_id>/
    ├── images_8/               # PNG 帧，8 个视角
    └── transforms.json         # 相机位姿（OpenGL c2w）
```

### 相机约定

数据集中 `w2c` / `transforms.json` 存储的是 **OpenGL（列主序）camera-to-world** 位姿。入库前统一转换为 **OpenCV world-to-camera** 并左乘 `diag(1, -1, -1, 1)`：

```
c2w = load(npz["w2cs"])                      # (T,4,4)  / transforms.json
w2c = np.linalg.inv(c2w)                     # world-to-camera
w2c_cv = np.diag([1,-1,-1,1]) @ w2c          # OpenCV 约定
```

相机内参（fx, fy, cx, cy）按原始分辨率归一化后存储为 `intrinsics (N,4)`。

---

## 2. 构建两个逐数据集 LMDB

两个数据集分别构建为独立 LMDB，再合并（见第 3 节）。构建脚本位于 `Wan21/scripts/data_preprocessing/`，需在 **项目根目录** 运行（脚本内部会 `cd` 到根目录并设置 `PYTHONPATH`）。

### 2a. sekai-game-walking LMDB

```bash
# 冒烟测试：只处理 2 个视频、每视频 1 个片段
MAX_VIDEOS=2 NUM_GPUS=1 bash Wan21/scripts/data_preprocessing/run_build_sekai_lmdb.sh

# 完整构建（默认 8 GPU 并行）
bash Wan21/scripts/data_preprocessing/run_build_sekai_lmdb.sh
```

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `MAX_VIDEOS` | `0` | 只处理前 N 个视频（`0` = 全部） |
| `CLIPS_PER_VIDEO` | `1` | 每个视频取 N 个片段 |
| `CLIP_STRIDE` | `0` | 片段间隔（`0` = 自动按 20 s 均匀采样） |
| `OUTPUT_DIR` | `./dataset/SekaiGameWalking` | LMDB 输出目录（`data.mdb`） |
| `NUM_GPUS` | `8` | 并行 GPU 数 |
| `AUTO_GPU` | `0` | `1` = 自动选择最空闲的 GPU |

> 注意：v2 流水线会覆盖 `OUTPUT_DIR` 为 `./dataset/sekai`，避免覆盖原始的 sekai-only LMDB（见第 3 节）。

### 2b. DL3DV-10K LMDB

```bash
# 冒烟测试：只处理 1 个场景
MAX_SCENES=1 NUM_GPUS=1 bash Wan21/scripts/data_preprocessing/run_build_dl3dv_lmdb.sh

# 完整构建（默认 8 GPU 并行）
bash Wan21/scripts/data_preprocessing/run_build_dl3dv_lmdb.sh
```

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `MAX_SCENES` | `0` | 只处理前 N 个场景（`0` = 全部） |
| `CLIPS_PER_SCENE` | `2` | 每个场景取 N 个片段 |
| `CLIP_STRIDE` | `0` | 片段间隔 |
| `OUTPUT_DIR` | `./dataset/DL3DV` | LMDB 输出目录 |
| `NUM_GPUS` | `8` | 并行 GPU 数 |
| `AUTO_GPU` | `0` | `1` = 自动选择最空闲的 GPU |

### LMDB 记录格式

| key | shape | dtype | 说明 |
|-----|-------|-------|------|
| `latents` | `(N, 20, 16, 60, 104)` | fp16 | VAE 编码后的隐变量（`B,T,C,H,W`） |
| `prompts` | 序列化文本 | - | 每帧/每片段的 prompt |
| `intrinsics` | `(N, 4)` | fp32 | `[fx, fy, cx, cy]`（归一化） |
| `poses` | `(N, 20, 7)` | fp32 | 每帧 `[tx,ty,tz,qx,qy,qz,qw]`（w2c 分解） |

---

## 3. 合并为 `./dataset/V2/data`

将两个逐数据集 LMDB 合并为一个训练 LMDB（`merge_v2_lmdb.py` 顺序读取各源并重新编号）：

```bash
# 仅合并两个已构建的 LMDB（无 GPU）
bash Wan21/scripts/data_preprocessing/run_build_v2_lmdb.sh

# 先重建再合并
BUILD_SEKAI=1 BUILD_DL3DV=1 bash Wan21/scripts/data_preprocessing/run_build_v2_lmdb.sh

# 4 GPU 顺序构建 + 合并（每个数据集依次处理，不并行）
bash Wan21/scripts/data_preprocessing/run_build_v2_4gpu_seq.sh
```

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `SEKAI_DATA` | `./dataset/sekai/data` | sekai LMDB 数据目录 |
| `DL3DV_DATA` | `./dataset/DL3DV/data` | DL3DV LMDB 数据目录 |
| `V2_DATA` | `./dataset/V2/data` | 合并后 LMDB 目录 |
| `BUILD_SEKAI` / `BUILD_DL3DV` | `0` | 设为 `1` 时先重建对应数据集 |

> 注意：v2 的 sekai LMDB 构建到 `./dataset/sekai`（而非 `./dataset/SekaiGameWalking`），原始 sekai-only LMDB 保持不变。

---

## 4. 训练 — Stage 1（Bidirectional SFT with camera）

```bash
# 默认 8 卡训练；AUTO_GPU=1 自动选卡，NUM_GPUS_PER_NODE 可指定卡数
bash Wan21/scripts/training/run_stage1_bidirectional_camera_v2.sh
```

- 入口：`Wan21/wan_train.py` → `CameraBidirectionalDiffusionTrainer`
- 模型：`CameraBidirectionalDiffusion`（非因果、均匀时间步、相机条件 PRoPE）
- 配置：`Wan21/configs/bidirectional_camera_v2.yaml`

关键超参：

| 配置项 | 值 |
|--------|-----|
| `trainer` | `camera_bidirectional_diffusion` |
| `data_path` | `./dataset/V2/data` |
| `batch_size` / `total_batch_size` | `2` / `16` |
| `lr` | `2e-6` |
| `seed` | `0` |
| `image_or_video_shape` | `[1, 20, 16, 60, 104]` |
| `num_frame_per_block` | `4` |
| `use_camera` / `causal` | `true` / `false` |
| `model_kwargs.timestep_shift` | `5.0` |
| `sharding_strategy` | `hybrid_full` |
| `gradient_checkpointing` | `true` |

**监控与断点续训**

- 日志：`logs/bidirectional_camera_v2/`（wandb 项目 `bidirectional_camera_v2`）
- 每 1000 步保存 `checkpoint_model_<step>/model.pt`
- 损失曲线（离线，从 wandb 缓存读取）：

```bash
python Wan21/scripts/training/plot_offline_loss.py --out loss_curve.png --csv loss_curve.csv
```

**发布最佳权重**

```bash
BEST_STEP=001000
mkdir -p ./ckpts/Wan21/Action2V/bidirectional
mv logs/bidirectional_camera_v2/checkpoint_model_${BEST_STEP}/model.pt \
   ./ckpts/Wan21/Action2V/bidirectional/model.pt
```

---

## 4.5 训练 — Stage 2（因果长时域 + FOV/时间记忆）

Stage 2 把目标从 20 隐变量帧双向改为 **240 隐变量帧（60 s）因果世界模型**，并引入
HY-WorldPlay 风格的 **FOV + 时间双召回记忆**。设计方法详见
[`docs/stage2_design.md`](docs/stage2_design.md)。

```bash
# 构建长轨迹 LMDB（sekai -> 240 隐变量帧；DL3DV -> 整场景）
python Wan21/scripts/data_preprocessing/build_long_lmdb.py --dataset sekai \
    --data_dir /home/lmy/lmy/datasets/sekai-game-walking/extracted/sekai-game-walking \
    --csv_path /home/lmy/lmy/datasets/sekai-game-walking/train/sekai-game-walking.csv \
    --output_dir ./dataset/SekaiLong \
    --vae_path Wan21/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth

python Wan21/scripts/data_preprocessing/build_long_lmdb.py --dataset dl3dv \
    --data_dir /home/lmy/lmy/datasets/DL3DV \
    --output_dir ./dataset/DL3DVLong \
    --vae_path Wan21/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth

# 训练（8 卡；AUTO_GPU=1 自动选卡）
bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh
```

- 入口：`Wan21/wan_train.py` → `CameraMemoryDiffusionTrainer`
- 模型：`CameraMemoryDiffusion`（因果 + PRoPE + 记忆时间步重噪 + 当前 chunk 损失掩码）
- 数据：`CameraMemoryLMDBDataset`（从完整轨迹抽取 24 隐变量帧记忆窗口）
- 配置：`Wan21/configs/causal_camera_memory.yaml`

关键超参：

| 配置项 | 值 | 说明 |
|--------|-----|------|
| `trainer` | `camera_memory_diffusion` | Stage 2 trainer |
| `image_or_video_shape` | `[1, 24, 16, 60, 104]` | 24 隐变量帧窗口 |
| `causal` / `use_camera` | `true` / `true` | 因果 + PRoPE |
| `teacher_forcing` | `false` | 单张量因果前向 |
| `memory_frames` / `temporal_context_size` / `pred_latent_size` | `20` / `12` / `4` | 记忆窗口构成 |
| `memory_timestep_min/max` | `500` / `985` | 记忆帧重噪区间 |
| `model_kwargs.timestep_shift` | `5.0` | 与 Stage 1 一致 |

---

## 5. 推理 — 相机控制生成

### 5a. 单条轨迹生成

```bash
bash Wan21/scripts/inference/run_infer_bidirectional_camera.sh
```

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `CONFIG_PATH` | `Wan21/configs/bidirectional_camera_v2.yaml` | 训练配置 |
| `CHECKPOINT_PATH` | `./ckpts/Wan21/Action2V/bidirectional/model.pt` | 权重 |
| `DATA_PATH` | `Wan21/examples/demos_sekai.txt` | 输入文本 |
| `OUTPUT_FOLDER` | `outputs/` | 输出目录 |
| `SP_SIZE` | `1` | 序列并行度 |
| `TRAJECTORY` | `w*19` | 轨迹（如 `w*19` / `a*19` / `s*19` / `d*19`） |
| `TRAJECTORY_PATH` | 空 | 自定义轨迹文件（覆盖 `TRAJECTORY`） |

> 该入口未显式传内参时，`intrinsics` 默认 `[0.5, 0.5, 0.5, 0.5]`。如需自定义内参，可直接调用 `wan_inference.py` 并传 `--intrinsics`。

### 5b. 检查点扫描

对 `demos_sekai.txt` 上的多个 step 依次推理（用于挑最佳 step）：

```bash
# 默认扫 steps 1000..8000
bash Wan21/scripts/inference/run_stage1_ckpt_sweep.sh

# 自定义
OUTPUT_ROOT=outputs/my_sweep LOG_ROOT=logs/my_sweep \
  STEPS="1000,2000,4000" bash Wan21/scripts/inference/run_stage1_ckpt_sweep.sh
```

### 5c. DL3DV 轨迹转 npz

从 DL3DV 场景的 `transforms.json` 提取相机轨迹，供推理使用：

```bash
python Wan21/scripts/inference/dl3dv_to_npz.py --scene <scene_id> --out <traj.npz>
```

---

## 6. 模型权重（符号链接）

模型权重通过符号链接指向原项目，**不在本仓库内重复存储**：

- `ckpts/` → `/home/lmy/lmy/minwm/minwm/ckpts`
- `Wan21/wan_models/Wan2.1-T2V-1.3B` → `../../ckpts/Wan2.1-T2V-1.3B`

依赖的权重：

| 组件 | 路径 |
|------|------|
| VAE / T5 / DiT | `Wan21/wan_models/Wan2.1-T2V-1.3B/*` |
| 默认配置 | `Wan21/configs/default_config.yaml` |
| Stage 1 发布权重 | `./ckpts/Wan21/Action2V/bidirectional/model.pt` |

---

## 7. 文件清单

```
MAI-WM/
├── README.md
├── requirements.txt
├── .gitignore
├── ckpts/                                # 符号链接 → 原项目 ckpts
├── docs/
│   └── stage2_design.md                  # Stage 2 设计文档
├── Wan21/
│   ├── wan_train.py                      # 训练入口（camera_bidirectional_diffusion / camera_memory_diffusion）
│   ├── wan_trainer/
│   │   ├── camera_bidirectional_diffusion.py   # Stage 1 trainer
│   │   └── camera_memory_diffusion.py          # Stage 2 trainer
│   ├── model/
│   │   ├── camera_bidirectional_diffusion.py   # Stage 1 模型（PRoPE 相机条件）
│   │   ├── camera_memory_diffusion.py          # Stage 2 模型（因果 + 记忆）
│   │   └── ...
│   ├── configs/
│   │   ├── default_config.yaml
│   │   ├── bidirectional_camera_v2.yaml        # Stage 1 训练配置
│   │   └── causal_camera_memory.yaml           # Stage 2 训练配置
│   ├── scripts/
│   │   ├── data_preprocessing/
│   │   │   ├── build_long_lmdb.py              # Stage 2 长轨迹 LMDB 构建
│   │   │   ├── run_build_sekai_lmdb.sh
│   │   │   ├── run_build_dl3dv_lmdb.sh
│   │   │   ├── run_build_v2_lmdb.sh
│   │   │   ├── run_build_v2_4gpu_seq.sh
│   │   │   └── merge_v2_lmdb.py
│   │   ├── training/
│   │   │   ├── run_stage1_bidirectional_camera_v2.sh
│   │   │   ├── run_stage2_causal_camera_memory.sh
│   │   │   └── plot_offline_loss.py
│   │   └── inference/
│   │       ├── run_infer_bidirectional_camera.sh
│   │       ├── run_stage1_ckpt_sweep.sh
│   │       └── dl3dv_to_npz.py
│   ├── wan_utils/
│   │   ├── dataset.py                         # CameraLatentLMDBDataset + CameraMemoryLMDBDataset
│   │   └── memory.py                          # FOV + 时间双召回记忆（NumPy）
│   ├── wan/modules/causal_model.py            # 因果注意力（含单张量路径修复）
│   └── wan_models/Wan2.1-T2V-1.3B/      # 符号链接 → 原项目权重
└── shared/
    ├── algorithms/flow_matching.py       # 流匹配目标 / 损失（mask 广播修复）
    ├── sp/                               # 序列并行
    └── ...
```

---

## 8. 冒烟测试清单（已验证）

迁移时按以下步骤逐项核对，确保与原项目行为一致（测试代码与产物均已清理）：

1. **数据一致性**：对同一 sekai/DL3DV 场景构建 LMDB，`data.mdb` 与原项目 **逐字节一致**。
2. **相机逻辑一致性**：`build_viewmats_and_Ks` / `parse_trajectory` 输出与原项目 **哈希一致**。
3. **导入链**：`PYTHONPATH="$PWD/Wan21:$PWD/shared"` 下完整导入无报错。
4. **训练计算一致性**：固定 seed，`CameraBidirectionalDiffusion.generator_loss` 前向 + 反向的损失值与梯度与原项目 **完全一致**。
5. **推理配置**：默认推理配置指向 `bidirectional_camera_v2.yaml` 与 Stage 1 权重。

### Stage 2 冒烟测试（已验证）

1. **长轨迹构建**：`build_long_lmdb.py` 端到端产出 `(240, 16, 60, 104)` 隐变量轨迹。
2. **记忆数据集**：`CameraMemoryLMDBDataset.__getitem__` 返回
   `clean_latent (24,16,60,104)`、`viewmats (24,4,4)`、`Ks (24,3,3)`、
   `memory_mask (24,)`（20 True 记忆帧 + 4 False 当前 chunk）。
3. **模型前向/反向**：`CameraMemoryDiffusion.generator_loss` 在 GPU 上跑通，
   loss 与梯度范数有限（无 NaN）。
4. 冒烟测试代码与临时 LMDB 已按用户要求清理。

### 运行环境

- conda 环境：`minwm`（`/home/lmy/anaconda3/envs/minwm/bin/python`，torch 2.9.1+cu128）
- GPU：8× NVIDIA H20（97 GB）

```bash
export PATH=/home/lmy/anaconda3/envs/minwm/bin:$PATH
export PYTHONPATH="$PWD/Wan21:$PWD/shared:$PYTHONPATH"
```

所有脚本需在 **项目根目录** 运行（`Wan21/wan_models/...`、`Wan21/configs/...` 等为 cwd 相对路径）。
