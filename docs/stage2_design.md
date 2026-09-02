# Stage 2 设计文档 — 因果长时域世界模型（FOV + 时间双召回记忆）

本文件记录 **Stage 2** 的设计动机、方法选型与实现细节。Stage 2 在 Stage 1
（`minwm` 双向相机 SFT，20 个隐变量帧）基础上，将训练目标改为 **240 隐变量帧
（60 秒）因果世界模型**，并引入 HY-WorldPlay 风格的 **FOV + 时间双召回记忆机制**
来规避长序列上全注意力不可行的问题。

---

## 1. 目标

| 项 | Stage 1（现状） | Stage 2（本文档） |
|----|----------------|------------------|
| 帧数 | 20 隐变量帧 | 240 隐变量帧（= 960 视频帧 = 60 s） |
| 时序建模 | 双向（non-causal） | 因果（causal, 块级下三角注意力） |
| 相机条件 | PRoPE | PRoPE（不变） |
| 长序列方案 | 无（短片段） | 记忆窗口 + 因果注意力 |
| 训练目标 | 双向流匹配 SFT | 因果流匹配（仅当前 chunk 回归） |

---

## 2. 长度选取依据（不拍脑袋，参照同类方法）

综合三篇关键工作（WorldPlay / Infinite-World / SANA-WM）后确定 **240 隐变量帧**：

| 方法 | 时域长度 | 换算（隐变量帧） |
|------|---------|------------------|
| **SANA-WM** | 960 视频帧 @ 16 fps = 60 s | **240**（4× 时域压缩） |
| **HY-WorldPlay** | 最长 640 视频帧（~40 s） | 最多 ~160（4×） |
| **Infinite-World** | 1000 帧地平线（多步 AR） | 单步 + 多步 rollout |

结论：分钟级视频生成方法的共识是 **960 视频帧 @ 16 fps = 60 s**。在 Wan VAE
**4× 时域压缩**下对应 **240 隐变量帧**。因此 Stage 2 的完整轨迹长度取 **240**，
与 SANA-WM 的 60 秒约定完全一致。

数据侧对应关系：

- **sekai-game-walking**：1800 帧 @ 30 fps（60 s）→ 抽帧到 **960 帧 @ 16 fps** →
  VAE 编码为 **240 隐变量帧**。
- **DL3DV-10K**：单场景 ~300 帧（无固定 fps）→ ~75 隐变量帧，短于 240，但记忆窗口
  只需 `≥ window_frames`，仍可参与训练（作为较短轨迹样本）。

> 训练并不直接吃满 240 帧的完整上下文 —— 而是从完整轨迹中**随机抽取一个
> 24 隐变量帧的记忆窗口**（见第 3 节），因此 DL3DV 的短轨迹也能被复用。

---

## 3. 记忆机制：FOV + 时间双召回（HY-WorldPlay 风格）

长序列 + 全注意力不可行（240 帧的二次注意力显存/计算爆炸）。参照 WorldPlay 的
记忆公式，训练时只构造一个**固定 24 隐变量帧窗口**，其中：

- **时间记忆（temporal memory）**：当前 chunk 之前的最近 `temporal_context_size = 12` 帧。
- **空间记忆（spatial memory）**：与当前 chunk **FOV 最重叠**的若干历史 4 帧 chunk
  （长期地点重访），始终锚定首 chunk `[0,1,2,3]`。
- **当前 chunk（current）**：最后 `pred_latent_size = 4` 帧，作为回归目标。

窗口大小 = `memory_frames(20) + pred_latent_size(4) = 24`。

### 3.1 FOV 重叠相似度（蒙特卡洛）

在相机周围采样 `n_points=20000` 个球内点（`radius=8.0`，`seed=0`），按水平/垂直 FOV
（`fov_h=60°`、`fov_v=35°`）判断点是否落入两帧的视锥，以

```
similarity = |curr_FOV ∩ hist_FOV| / |curr_FOV|
```

度量两帧"看到了多少相同的东西"。由于入库时位姿做了**首帧对齐 + 单位尺度归一化**，
FOV 重叠退化为纯角度重叠，尺度不变，正好统一 sekai / DL3DV 两种尺度。

### 3.2 选择逻辑

```
select_memory_window(w2c, current_frame_idx):
    temporal  = [current-12 .. current-1]           # 12 帧短期上下文
    spatial   = [0,1,2,3] + 按 FOV 距离最小取 4 帧 chunk（补齐到 8 帧）
    memory    = temporal ∪ spatial                  # 20 帧
    current   = [current .. current+4)              # 4 帧
    return sorted(memory ∪ current)                 # 24 帧
```

以 `select_prob=0.8` 概率使用 FOV+时间记忆选择，其余 20% 退化为普通连续窗口
（正则化，对齐 HY-WorldPlay 的 80/20 划分）。

### 3.3 为什么需要"记忆时间步"重噪（memory timestep）

如果记忆帧直接喂**干净的真值**，模型会过度依赖完美上下文，推理时（没有真值）就会
崩。WorldPlay 的做法是给记忆帧施加**重噪声** `randint(500, 985)`，强制模型从
"残缺/幻觉的记忆"中召回语义，而当前 chunk 用正常的流匹配调度。对应配置：

```
memory_timestep_min: 500
memory_timestep_max: 985
```

### 3.4 损失只回归当前 chunk

记忆帧是**上下文而非回归目标**，故流匹配损失用 `memory_mask` 掩掉记忆帧，只对
最后 `pred_latent_size` 帧求平均：

```
loss = flow_matching_loss(flow_pred, target, weight, mask=(~memory_mask))
```

---

## 4. 模型与关键代码改动

### 4.1 模型

`Wan21/model/camera_memory_diffusion.py::CameraMemoryDiffusion`，继承
`CameraCausalDiffusion`，仅重写 `generator_loss`：

1. 正常采样当前 chunk 的流匹配时间步；
2. `torch.where(memory_mask, mem_timestep, timestep)` 把记忆帧替换为重噪声时间步；
3. **不启用 teacher forcing**（`clean_x=None, aug_t=None`），单次因果前向；
4. 损失用 `memory_mask` 掩到当前 chunk。

### 4.2 关键修复：单张量因果前向路径

`CausalWanSelfAttention.forward`（`Wan21/wan/modules/causal_model.py`）原本在
"非 teacher-forcing、无 kv-cache"分支里写死：

```python
assert False, "Diffusion Forcing is currently not supported. Only Teacher Forcing is supported."
```

记忆条件化正是需要这条路径（记忆帧 + 当前 chunk 一次性因果前向，无 clean/noisy 拆分）。
已改为完整的单张量因果注意力路径：`rope_apply` → 补零到 128 的倍数 → `flex_attention`
（块级因果 mask）→ PRoPE 第二条注意力路径（相机）→ 融合输出。这是 Stage 2 能跑通的
**最关键改动**。

### 4.3 损失工具修复

`shared/algorithms/flow_matching.py::flow_matching_loss` 的 `mask` 参数原先直接
`loss[mask]`，无法广播尾部单例维度（如 `(B,F,1,1,1)` → `(B,F,C,H,W)`）。已改为
`mask.broadcast_to(loss.shape)` 后再布尔索引。

---

## 5. 数据预处理

`Wan21/scripts/data_preprocessing/build_long_lmdb.py` 与 Stage 1 的逐片段构建不同，
它存储**整条轨迹**，训练时再按记忆机制切窗。LMDB schema：

| key | shape | dtype | 说明 |
|-----|-------|-------|------|
| `latents_{i}_data` | `(F_i, 16, 60, 104)` | fp16 | 变长完整轨迹 |
| `prompts_{i}_data` | 文本 | str | 逐条 caption |
| `intrinsics_{i}_data` | `(4,)` | fp32 | `[fx,fy,cx,cy]` 归一化 |
| `poses_{i}_data` | `(F_i, 7)` | fp32 | `[tx,ty,tz,qx,qy,qz,qw]` w2c |
| `lengths_{i}_data` | `(1,)` | int32 | `= F_i` |

元数据：`latents_shape=(N,C,H,W)`、`poses_shape=(N,7)`、`lengths_shape=(N,1)` 只存
固定维度，逐帧长度从 `lengths` 行读回。

相机约定与 Stage 1 完全一致（OpenCV w2c、归一化内参），`build_viewmats_and_Ks`
在加载时做首帧对齐 + 单位尺度归一化。

```bash
# sekai -> 240 隐变量帧轨迹
python Wan21/scripts/data_preprocessing/build_long_lmdb.py --dataset sekai \
    --data_dir /home/lmy/lmy/datasets/sekai-game-walking/extracted/sekai-game-walking \
    --csv_path /home/lmy/lmy/datasets/sekai-game-walking/train/sekai-game-walking.csv \
    --output_dir ./dataset/SekaiLong \
    --vae_path Wan21/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth

# DL3DV -> 整场景轨迹
python Wan21/scripts/data_preprocessing/build_long_lmdb.py --dataset dl3dv \
    --data_dir /home/lmy/lmy/datasets/DL3DV \
    --output_dir ./dataset/DL3DVLong \
    --vae_path Wan21/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth

# 多卡（torchrun）：
# torchrun --nproc_per_node=8 Wan21/scripts/data_preprocessing/build_long_lmdb.py --dataset sekai ...
```

---

## 6. 训练配置与启动

配置：`Wan21/configs/causal_camera_memory.yaml`；启动脚本：
`Wan21/scripts/training/run_stage2_causal_camera_memory.sh`。

关键超参：

| 配置项 | 值 | 说明 |
|--------|-----|------|
| `trainer` | `camera_memory_diffusion` | Stage 2 trainer |
| `image_or_video_shape` | `[1, 24, 16, 60, 104]` | 24 隐变量帧窗口 |
| `causal` / `use_camera` | `true` / `true` | 因果 + PRoPE |
| `teacher_forcing` | `false` | 单张量因果前向 |
| `num_frame_per_block` | `4` | 因果块粒度 |
| `memory_frames` | `20` | 记忆帧数 |
| `temporal_context_size` | `12` | 时间上下文帧数 |
| `pred_latent_size` | `4` | 当前 chunk 帧数 |
| `memory_timestep_min/max` | `500` / `985` | 记忆帧重噪区间 |
| `model_kwargs.timestep_shift` | `5.0` | 与 Stage 1 一致 |

```bash
# 8 卡训练；AUTO_GPU=1 自动选卡
bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh
```

---

## 7. 新增/改动文件清单

| 文件 | 说明 |
|------|------|
| `Wan21/wan_utils/memory.py` | FOV + 时间双召回记忆（NumPy 移植） |
| `Wan21/wan_utils/dataset.py` | 新增 `CameraMemoryLMDBDataset` + `build_viewmats_and_Ks` |
| `Wan21/scripts/data_preprocessing/build_long_lmdb.py` | 长轨迹 LMDB 构建（变长完整序列） |
| `Wan21/model/camera_memory_diffusion.py` | `CameraMemoryDiffusion`（记忆时间步 + 损失掩码） |
| `Wan21/model/__init__.py` | 注册 `CameraMemoryDiffusion` |
| `Wan21/wan_trainer/camera_memory_diffusion.py` | Stage 2 trainer |
| `Wan21/wan_trainer/__init__.py` | 注册 `CameraMemoryDiffusionTrainer` |
| `Wan21/wan_train.py` | 训练入口 dispatch 新增分支 |
| `Wan21/configs/causal_camera_memory.yaml` | Stage 2 配置 |
| `Wan21/scripts/training/run_stage2_causal_camera_memory.sh` | Stage 2 启动脚本 |
| `Wan21/wan/modules/causal_model.py` | 单张量因果前向路径（关键修复） |
| `shared/algorithms/flow_matching.py` | mask 广播修复 |

---

## 8. 已验证（冒烟测试）

- `CameraMemoryLMDBDataset.__getitem__` 返回 `clean_latent (24,16,60,104)`、
  `viewmats (24,4,4)`、`Ks (24,3,3)`、`memory_mask (24,)`（20 True + 4 False）。
- 构建脚本端到端产出 2 条 240 隐变量帧轨迹。
- `CameraMemoryDiffusion.generator_loss` 在 GPU 上前向 + 反向通过，loss 与梯度范数
  有限（无 NaN）。
- 测试代码与临时 LMDB 已清理（用户要求不保留冒烟测试代码）。
