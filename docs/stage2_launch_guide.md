# Stage 2 预处理与训练启动指南

执行顺序是：**全量预处理 → LMDB 校验 → Stage 2 训练**。

本文按当前机器上**单机 8 卡全部空闲**的情况说明，使用已有的 `mai` Conda 环境。**不需要重新训练 Stage 1**，Stage 2 从已有的 [Stage 1 第 8000 步权重](../checkpoints/stage1/8000/model.pt)初始化。

原始数据已整理完成。2026-10-16 已清理两个阶段的旧测试 LMDB 和上次中断的 1,787 条旧版 Sekai 分片；原始数据和训练权重保留。**目前需要先生成全量 LMDB，再开始正式训练。**

相关入口：

- [Stage 2 预处理脚本](../Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh)
- [Stage 2 训练脚本](../Wan21/scripts/training/run_stage2_causal_camera_memory.sh)
- [Stage 2 训练配置](../Wan21/configs/causal_camera_memory.yaml)
- [Stage 2 设计说明](./stage2_design.md)

## 1. 准备终端和环境

建议先创建 tmux 会话，避免断开连接导致任务退出：

```bash
tmux new -s mai-stage2
```

然后在会话内执行：

```bash
source /mnt/3fs/hy/home-hongyuanzhu/mingyu/anaconda3/etc/profile.d/conda.sh
conda activate /mnt/3fs/hy/test_model/.trellis2-runtime/envs/mai

cd /mnt/3fs/hy/home-hongyuanzhu/mingyu/MAI-WM
export PYTHONPATH="$PWD/Wan21:$PWD/shared${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p logs/stage2
set -o pipefail

nvidia-smi
```

确认这些卡上的其他任务已退出，**不能只看 GPU 利用率暂时为 0%**。`set -o pipefail` 用于避免 `tee` 掩盖前面程序的失败状态。

**下面任何一步失败，都先解决错误，不要继续下一步。** 如果换了终端或新建了 tmux 会话，需要重新执行环境准备命令。

## 2. 执行全量 Stage 2 预处理

### 2.1 默认启动：一条命令

在已经激活 `mai` 环境的终端运行：

```bash
bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

以下默认值已写入脚本，不需要每次在命令前设置：

| 设置 | 默认行为 |
|------|----------|
| GPU | 8 个进程，使用 0–7 号卡；显式设置的 `CUDA_VISIBLE_DEVICES` 会保留 |
| 数据集 | 全量 Sekai＋DL3DV，不限制视频/场景数量 |
| Caption | 使用已有的 `data/raw/sekai-game-walking/train/sekai-game-walking.csv` |
| 解压 | 不重复解压已经整理好的原始数据 |
| 输出 | `data/processed/stage2`，与训练默认路径一致 |
| `RESUME=1` | 无输出就开始；有断点就续跑；完整源库校验通过则复用 |

若需要留存终端日志，可选用：

```bash
bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh \
  2>&1 | tee "logs/stage2/preprocess_$(date +%Y%m%d_%H%M%S).log"
```

脚本依次执行：

1. 编码 Sekai，生成 `data/processed/stage2/sekai/data`。
2. 编码 DL3DV，生成 `data/processed/stage2/dl3dv/data`。
3. 自动合并到 `data/processed/stage2/combined/data`，并检查训练课程覆盖。

默认参数由训练配置派生：**16 FPS、480×832、每个窗口最多 493 个视频帧／124 个 latent**，不需要另外设置这些参数。DL3DV 保留图片序列顺序，不把它的采样间隔当成已知真实 FPS。

原始数据整理时，79 个损坏或缺失必要内容的 DL3DV 场景已被移到预处理根目录之外。另有 **23 个完整但不足最低 125 帧的场景**，Stage 2 会正常记录 `trajectory too short` 并跳过；不要通过补帧或降低课程要求来绕过检查。

### 2.2 续跑与强制重建：只用一个开关

**正常中断后直接重跑 2.1 的同一条命令，不需要增加任何参数。** 默认 `RESUME=1` 并不要求必须有断点：没有分片且没有完整源库，就从头开始。

- 原命令若覆盖过默认值，续跑必须保留相同值。不能在恢复时改变 GPU 进程数、`procs_per_gpu`、种子、分辨率、窗口、caption、输入或权重，也不能中途升级相关代码/运行环境。不匹配或数据损坏会明确报错，不会默认覆盖。
- 已提交的样本不重新编码；未提交的当前样本重新处理。坏样本的跳过位置同样保存，不会因条数与任务数不同而错位。
- 已编码完的分片可直接合并；已完整发布且校验匹配的 Sekai/DL3DV 源库不再加载 VAE。最后由脚本重新生成合并库并安全替换，无需另设覆盖开关。
- 恢复不是立刻跳到 VAE：先重新扫描任务、完整计算源文件/权重等的 SHA256，再读取已保存行进行校验。`Discover ...`、`Verify input SHA256`、`Verify saved jobs` / `Verify published jobs` 显示这些阶段的进度；大量数据的核验耗时正常，不能按这一阶段 GPU 利用率判断卡住。

只有确定要丢弃断点、从头编码时才用：

```bash
RESUME=0 bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

`0` 会清理选定数据集的旧 rank 分片并重做；已有完整源库、合并库分别在新结果成功发布后才替换。**重做中断后，恢复默认 `1` 继续；一直用 `0` 就会一直重新开始。** 不要在训练正在读取数据库时执行重建或合并。若要同时保留旧、新两套数据，指定新的 `OUTPUT_ROOT`。

不再提供旧分片重编码核验模式，本机旧记录已删除。直接调用 Python 构建器时，默认自动恢复，`--no-resume` 对应强制重建。

### 2.3 可选参数与 Stage 1

参数默认值集中在脚本顶部，可用环境变量覆盖；完整列表见 [README 参数表](../README.md#dl3dv-与合并)，也可直接查看帮助：

```bash
bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh --help
```

常用可选项：`NUM_GPUS`、`CUDA_VISIBLE_DEVICES`、`DATASETS`、`OUTPUT_ROOT`、`SEKAI_CSV`、`CONFIG_PATH`。`BUILD_DATA=0` 只做 CPU 合并；`MAX_VIDEOS` / `MAX_SCENES` 仅用于有意限制数据量，做小规模调试时必须另设临时输出目录，测试完成后清理，不能污染正式输出。

Stage 1 也已统一成相同的默认启动与续跑方式：

```bash
bash Wan21/scripts/data_preprocessing/run_stage1_preprocessing.sh
```

使用非默认输出目录时，后续 CPU 校验路径和训练配置中的 `data_path` 必须同步修改。修改预处理参数时应重建，不能把不同参数的结果拼成一个源库。

### 2.4 结果一致性的范围

这里的一致指**相同条件下，新版本续跑与新版本一次性完成的有序 LMDB 键和值一致**，不是 LMDB 物理文件逐字节相同。新版本启用确定性算法、关闭 cuDNN benchmark/TF32，并按任务独立设置随机种子；不支持确定性执行的算子会报错，不自动退回不确定模式。

前提是原始数据在整个处理期间保持不变，解码及坏样本判定稳定，硬件、驱动和软件环境相同。已有跳过记录会保留；不能承诺瞬态解码错误、换 GPU 架构/驱动/依赖或旧版非确定性运行也逐位相同。回归测试验证了 CPU 下真实进程中断、跳过/重复/变长窗口、多 rank 顺序、合并恢复及完整键值相等；这不等于已经验证本机八卡的全部数值行为。

## 3. 完成后做一次完整 CPU 校验

```bash
CUDA_VISIBLE_DEVICES='' python -m wan_utils.stage2_data \
  --data_path data/processed/stage2/combined/data \
  --training_config Wan21/configs/causal_camera_memory.yaml \
  --check_records
```

这会读取全部 latent／相机记录，检查内容、形状、时基以及训练课程覆盖，不占用 GPU，但需要读取整个 LMDB。

根据 2026-10-15 已检查的原始数据，**没有额外解码或编码异常时，预计为 13,356 条记录**：

- Sekai：3,236 个窗口。
- DL3DV：10,120 个窗口。

确认校验成功、记录数量符合预期，再开始训练。若数量不符，应先检查预处理输出中的跳过原因和错误，而不是直接训练。

## 4. 启动 Stage 2 训练

建议每次使用独立输出目录，避免混淆已有日志和权重：

```bash
RUN_ID=$(date +%Y%m%d_%H%M%S)

NUM_GPUS_PER_NODE=8 WORLD_SIZE=1 RANK=0 AUTO_GPU=0 \
STAGE1_CKPT=checkpoints/stage1/8000/model.pt \
CHECKPOINT_DIR="checkpoints/stage2/$RUN_ID" \
LOG_DIR="logs/stage2/$RUN_ID" \
bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh \
  --max_steps 12000 \
  2>&1 | tee "logs/stage2/train_${RUN_ID}.log"
```

说明：

- `12000` 是一个**有限训练预算示例**，单位是 optimizer step，可以按实验计划调整；不指定时当前默认 `max_steps=0`，会无限训练。
- 当前配置为每卡 batch 1、梯度累积 2，8 卡有效 batch 为 **`1 × 8 × 2 = 16`**。
- 训练会读取预处理生成的 `data/processed/stage2/combined/data`。
- `STAGE1_CKPT` 指定生成器初始化权重，不需要重新执行 Stage 1 训练。
- WandB 默认离线记录；训练日志目录由 `LOG_DIR` 指定。
- 生成器检查点保存在 `CHECKPOINT_DIR` 下的 `checkpoint_model_<step>/model.pt`。

想先检查 GPU 训练能否启动，可以将 `--max_steps 12000` 改为 `--max_steps 20 --no_save` 试跑。确认启动正常后，再生成一个新的 `RUN_ID`，从 Stage 1 权重正式启动训练。短试跑只用于检查启动流程，不代表已经验证后期课程和回放阶段。

## 5. 只有部分 GPU 空闲时

**全新预处理任务可以减少 `NUM_GPUS`；恢复已有断点不能改变原进程数。训练也不能只减少 `NUM_GPUS_PER_NODE`。**

例如仅使用 4 张卡：

- 将 `CUDA_VISIBLE_DEVICES` 设置为实际空闲的 4 张卡的编号。
- 全新预处理设置 `NUM_GPUS=4`；若原来是八卡断点，需等待八卡可用，或明确设置 `RESUME=0` 以四卡重做（也可换新输出目录），不能用四卡续接八卡分片。
- 训练另存一份配置，将 `grad_accum_steps` 改为 `4`，保持 `batch_size=1`、`total_batch_size=16`。
- 训练设置 `NUM_GPUS_PER_NODE=4`，并通过 `CONFIG_PATH` 指定另存的配置。

单节点下，有效 batch 必须满足：

```text
effective_batch = batch_size × GPU 数量 × grad_accum_steps
```

| GPU 数量 | 每卡 batch | 梯度累积 | 有效 batch |
|----------|------------|----------|------------|
| 8 | 1 | 2 | 16 |
| 4 | 1 | 4 | 16 |
| 2 | 1 | 8 | 16 |
| 1 | 1 | 16 | 16 |

不要只改变可见卡数而保留不匹配的训练配置，训练入口会拒绝启动。

## 6. 离开和返回 tmux

在 tmux 内，按 **Ctrl+B，松开后再按 D**，可以离开会话而不停任务。

重新连接后返回会话：

```bash
tmux attach -t mai-stage2
```
