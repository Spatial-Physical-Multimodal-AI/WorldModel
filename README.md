# MAI-WM

基于 **Wan2.1-T2V-1.3B + PRoPE** 的相机受控视频生成项目，采用“**双向适配 → 短程因果化 → 长程记忆扩展 → 后续蒸馏**”的分阶段路线。文本描述场景，相机外参和内参提供运动条件；动作不是通过提示词中的移动描述输入模型。

文档基准：**2026-11-02 的代码与配置**。本文是项目入口；方法与操作分别集中在两份文档中，避免不同阶段的实验参数混用。

| 文档 | 内容 |
|---|---|
| [方法设计](docs/method.md) | 数据与相机约定、首帧编码、FM 目标、因果可见性、GeoRecall 几何召回、损失与限制 |
| [配置与运行指南](docs/operations.md) | 环境安装、数据准备、各阶段训练与推理、完整恢复、检查与排障、当前服务器运行位置 |

## 当前训练路线

| 阶段 | 任务与直接监督 | 入口与配置 |
|---|---|---|
| Stage 1 | 双向相机条件适配；20 个 latent 的整段 FM | [wan_train.py](Wan21/wan_train.py)、[bidirectional_camera_v2.yaml](Wan21/configs/bidirectional_camera_v2.yaml) |
| Stage 2 | 短程因果转换；5 个四-latent 块全部参与 teacher-forcing FM | [stage2_train.py](Wan21/stage2_train.py)、[stage2_short_causal.yaml](Wan21/configs/stage2_short_causal.yaml) |
| Stage 3 | GeoRecall 长程扩展；4 个目标块的 FM，加已观察视角回读监督 | [stage3_train.py](Wan21/stage3_train.py)、[stage3_georecall.yaml](Wan21/configs/stage3_georecall.yaml) |
| 后续蒸馏 | 在可靠、记忆条件一致的教师基础上研究少步生成与分布匹配 | **不属于当前 Stage 2/3 的训练目标** |

**当前 Stage 2 配方：**

- 从已有 Stage1/8000 严格初始化；全局 batch **32 = 每卡 1 × 8 卡 × 累积 4**，预算 **5000 个 optimizer steps**。
- 复用已有长轨迹 LMDB，每条记录只取**开头 20 个 latent**；不随机截取中间窗口，不重新预处理。
- 按记录自然 shuffle。当前库为 Sekai 3236 行、DL3DV 10120 行，约 **24.23% / 75.77%**；不强制每个 batch 的来源份额。
- 固定 LR `2e-6`，AdamW betas `(0, 0.999)`、weight decay `0.01`，梯度裁剪 `10`，噪声表索引 `[20, 980)`，文本条件丢弃率 `0`。
- Stage 1/2 的训练相机共用首相机对齐和单窗口最大位移归一化；这不是米制运动标定。
- Stage 2 推理默认 **50 步 UniPC、shift 5、CFG 3**，优先使用 EMA。训练中的 EMA 从第 200 步开始，decay `0.999`。

Stage 3 是**已实现、尚未完成正式训练和质量验证**的独立研究模块。它使用逐帧多尺度 CNN、相机/深度假设投影与去重融合，不是平均池化记忆，也不依赖外部游戏引擎。当前短程 Stage 2 不包含这些记忆模块。

## 快速开始

以下命令在 **Linux 服务器、仓库根目录**执行。先完成[环境配置](docs/operations.md#environment)，确认预训练资产、已有 LMDB 和初始化权重可用，并确认 GPU 已分配给当前任务。**已有训练运行时，不要重复执行启动命令。**

```bash
conda activate mai
cd /path/to/MAI-WM
export PYTHONPATH="$PWD/Wan21:$PWD/shared${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="/tmp/mai-${UID}"
export TORCHINDUCTOR_CACHE_DIR="$PWD/logs/compile_cache/inductor"
export TRITON_CACHE_DIR="$PWD/logs/compile_cache/triton"
export TORCHINDUCTOR_COMPILE_THREADS=2
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
set -o pipefail

RUN_ID="short_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "logs/stage2/$RUN_ID"
RESUME_FROM=none \
STAGE1_CKPT=checkpoints/stage1/8000/model.pt \
CHECKPOINT_DIR="checkpoints/stage2/$RUN_ID" \
LOG_DIR="logs/stage2/$RUN_ID" \
  bash Wan21/scripts/training/run_stage2_short_causal.sh \
  2>&1 | tee "logs/stage2/$RUN_ID/console.log"
```

`checkpoints/stage1/8000/model.pt` 是已有部署的路径约定，不是仓库附带的权重。首次使用其他 Stage 1 权重时，替换 `STAGE1_CKPT`。完整命令见运行指南中的 [Stage 1](docs/operations.md#stage1-training)、[Stage 2](docs/operations.md#stage2-training)、[Stage 3](docs/operations.md#stage3-training)、[恢复](docs/operations.md#recovery)与[推理](docs/operations.md#inference)。

## 数据、时长与控制边界

默认分辨率为 **480×832**，单个 latent 为 `16×60×104`。Wan VAE 的输出视频帧数为：

$$
N_{\mathrm{video}}=4F_{\mathrm{latent}}-3.
$$

20 个 latent 对应 77 帧，按 16 FPS 播放是 **4.8125 秒**。84/124 个 latent 分别对应 **20.8125/30.8125 秒**；这两个长度适用于 Stage 3，不能直接让固定 20-latent 的 Stage 2 入口生成。

Sekai 的长库使用真实源 FPS 构造固定时间网格；DL3DV 的 `ordered_images` 只声明图像顺序，不能据此声称具有真实 30 秒动态视频监督。数据 schema、起始窗口要求和相机尺度的影响见[方法设计](docs/method.md#data-camera)。

## 代码组织

```text
Wan21/
  configs/                         阶段配置与保留的历史配方
  scripts/data_preprocessing/       原始数据、VAE 编码、合并与恢复
  scripts/training/                 训练启动器
  stage2_train.py / stage2_infer.py  当前短程因果入口
  stage3_train.py / stage3_infer.py  GeoRecall 入口
  stages/common.py                 FSDP、优化器、EMA、日志与完整恢复
  stages/stage2/                   起始窗口、五块 FM、短程推理
  stages/stage3/                   几何召回、回访采样、损失与 rollout
  wan_utils/                       相机、LMDB、检查点与采样工具
  wan/                             Wan DiT、PRoPE、文本编码器与 VAE
shared/                            公共算法与并行支持
docs/method.md                     方法说明
docs/operations.md                 配置与运行指南
```

CCM 单目标记忆与 PAM-TF pooling 实验的代码和配置仍保留，但**不是当前训练入口**。历史方法索引见[运行指南附录](docs/operations.md#legacy)，不能跨配方混用完整状态恢复。

## 可复现性与限制

完整 checkpoint 保存模型、AdamW、EMA（启用后）及各 rank 的 RNG/数据游标/预取状态，但不保证不同 GPU、驱动或 CUDA 非确定性算子之间逐 bit 一致。模型能跑完、loss 下降或能输出长视频，都不等于控制准确或回环一致。

仓库不附带原始数据和预训练资产。使用与分发须遵守 [Wan2.1](https://github.com/Wan-Video/Wan2.1)、[Sekai](https://github.com/Lixsp11/sekai-codebase)、[DL3DV](https://github.com/DL3DV-10K/Dataset) 的相应条款；保留 [Wan 上游说明](Wan21/wan/README.md)及源码中的第三方版权声明。
