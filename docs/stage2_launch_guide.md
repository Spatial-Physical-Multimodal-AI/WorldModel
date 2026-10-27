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

### 2.5 显存与流式编码

Stage 2 默认逐条处理视频窗口，但**整条视频保留在 CPU，GPU 只接收当前时间块**：首块 1 帧，之后每块 4 帧，沿用 VAE 原有的跨块特征缓存。不是将各块当成独立视频重新编码；不缩短窗口、不降低分辨率、不改 FP32 计算或输出格式，也不需要增加启动参数。

VAE 的完整 FP32 参数约 0.47 GiB，而一条 493 帧、480×832 的 FP32 输入约 2.20 GiB。流式搬运避免让完整输入常驻显存；中间特征、时序缓存和卷积临时空间仍占显存。2026-10-16 在 GPU 0 只剩约 8.14 GiB 时，完整 493 帧 Sekai 窗口连续两次编码成功，输出逐字节一致；PyTorch 峰值已分配约 5.84 GiB、峰值预留约 7.00 GiB。预留包含已分配，但不包含 CUDA/NCCL 等额外开销，不能把 7 GiB 当成稳定运行所需的最低空闲显存。

GPU 对照样本验证了流式与整段驻 GPU 编码的输出逐字节一致（Sekai 1／17 帧，DL3DV 1／17／125 帧）；未在当前显存条件下完成旧版 493 帧整段驻 GPU 对照，不能将有限样本验证视为所有输入的逐位保证。报告位于 `data/reports/gpu_streaming_20261016/`。

同一显存占用条件下还通过了默认八进程 Shell 的端到端冒烟测试：4 条 Sekai 视频产生 8 个窗口，1 个真实 DL3DV 场景在独立临时目录提供 8 份只读链接以覆盖全部 rank，最终合并 16 条记录并逐条校验；再次执行默认恢复命令成功复用已完成源库。测试 LMDB、只读链接和临时目录均已清理，未改动正式输出；这些测试任务不属于全量预处理进度。

其他进程即使 GPU 利用率为 0%，其显存仍不可借用；若对方增加占用，共用仍可能 OOM。上面的显存数据仅适用于预处理，不代表 Stage 2 训练也能在相同余量下运行。

**代码升级会改变断点 manifest，不能直接续接旧代码的分片。** 本机 2026-10-16 18:56 那次 OOM 留下的八个 Sekai 分片均为 0 条记录；确认仍是这批空分片后，第一次使用本版本需显式重建：

```bash
RESUME=0 bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

这次启动之后若再中断，恢复默认命令（`RESUME=1`）继续，不能反复使用 `RESUME=0`。已有非空旧版分片时，应使用新的 `OUTPUT_ROOT` 保留旧结果，或在确认可丢弃后显式重建；不会自动绕过 manifest 校验。

### 2.6 CPU 合并、预读与中断清理

合并不运行 VAE，也不需要 GPU。公共合并函数默认为输入 LMDB 开启 `readahead=True`，适用于顺序读取较大的 latent，避免在 3FS 等共享文件系统上逐页等待；两个阶段的 rank 合并和数据集合并均使用此设置。不新增启动参数，不改变记录顺序、数值校验、SHA256 校验或事务同步方式。

若编码已全部完成，仅分布式收尾或合并失败，可使用现有完整分片离线合并，不重新编码：

```bash
CUDA_VISIBLE_DEVICES='' python Wan21/scripts/data_preprocessing/merge_sekai_ranks.py \
  --input_dir data/processed/stage2/sekai
```

合并先写源目录下的 `.data.build-<随机后缀>` 临时库，全部校验及写入成功后才发布为 `data/`，随后清理 `.rank_*` 源分片。正常 Ctrl+C 会清理本次临时库；SIGABRT、SIGKILL 等异常退出可能留下旧临时目录。旧临时库不参与下次合并，不必删除才能重启；确认没有任务使用后，可以清理明确识别出的临时目录，**不要删除已完成的 `.rank_*` 源分片**。

合并本身不从临时库断点恢复：重新启动会从第一条复制，但不会重算 VAE。不要为了重新合并而运行 `RESUME=0`。

预读调整只影响 I/O，不改变已有分片或其 manifest。已有完整分片仍可离线合并；但 `lmdb_utils.py` 包含在代码哈希中，后续使用新代码自动恢复／复用旧版本结果仍会严格检查合同，不会因这次性能调整自动豁免或改写旧 manifest。代码版本不匹配时，先处理兼容性，不要直接丢弃已编码数据。

### 2.7 已完成 Sekai，只继续 DL3DV

在项目根目录、已激活 `mai` 环境的终端运行：

```bash
DATASETS=dl3dv bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

仍然默认 8 卡、全量数据、流式输入、自动恢复。这个模式只生成或复用 `data/processed/stage2/dl3dv/data`，不进入 Sekai 构建器，不核验其旧代码合同，也不覆盖 combined；不把缺少已知真实 FPS 的 DL3DV 单独发布成完整课程训练库。中断后执行同一条命令继续，不使用 `RESUME=0`。

需要同时保留终端输出和新日志时：

```bash
mkdir -p logs/stage2
set -o pipefail
DATASETS=dl3dv bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh \
  2>&1 | tee "logs/stage2/dl3dv_$(date +%Y%m%d_%H%M%S).log"
```

两套源库都准备好后，仅进行 CPU 合并和训练课程校验：

```bash
BUILD_DATA=0 DATASETS="sekai dl3dv" \
  bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

本机不要改用 `torchrun --standalone`：该启动方式曾选用不可达的本机域名地址，导致 TCPStore 连接等待 300 秒后失败，编码进程尚未启动。Shell 使用静态 rendezvous、`127.0.0.1` 和 `MASTER_PORT`（默认 29502），不依赖该域名；端口冲突时换一个空闲的 `MASTER_PORT`。

Stage 2 的进程同步只传递完成状态和合并结果，现使用 CPU Gloo，脚本默认绑定 `lo`（可通过 `GLOO_SOCKET_IFNAME` 覆盖）。VAE 仍在 GPU 上以相同 FP32 算法编码；不再使用 NCCL 等待 CPU 磁盘合并。此代码变更仍受严格 manifest 校验约束，不自动修改已有断点。

2026-10-17 已在本机实测默认八卡启动：独立临时目录中的 8 个 DL3DV 任务完成真实 VAE 编码及源库合并，再次运行成功复用源库，有序 LMDB 键值摘要相同。测试使用同一真实场景的 8 份链接覆盖全部 rank，未访问正式 Sekai 构建入口、未创建 combined；临时输入链接和输出已清理。日志及结果保留在 `data/reports/stage2_dl3dv_launch_20261017/`，不计入正式预处理进度。

## 3. 完成后做一次完整 CPU 校验

```bash
CUDA_VISIBLE_DEVICES='' python -m wan_utils.stage2_data \
  --data_path data/processed/stage2/combined/data \
  --training_config Wan21/configs/causal_camera_memory.yaml \
  --check_records
```

这会读取全部 latent／相机记录，检查内容、形状、时基以及训练课程覆盖，不占用 GPU，但需要读取整个 LMDB。

Stage 2 数据读取现在对单个 LMDB 和分片目录均默认启用 `readahead=True`，覆盖训练初始化、训练取样、合并发布前校验及上述独立校验。无需额外开关，原训练命令不变，已有 LMDB 不需要重建。预读仅影响 CPU 文件读取，不改变 latent、相机、采样顺序或校验要求。即使使用 `buffers=True` 检查记录长度，py-lmdb 仍可能预先访问 payload 的页面；开启预读避免在 3FS 上反复逐页等待，但不能将全量预检变成零 I/O。

### 正式训练不重复扫描已校验的数据

当前训练配置默认 `data_prevalidated: true`：信任已完成合并校验且未被修改的 Combined。训练启动只加载 shape、`lengths` 和 `temporal`，建立采样索引；不读取或扫描所有 latent、相机和文本记录。无需为此重新编码、合并或修改启动命令。随后仍会打印课程统计，这表示根据轻量索引生成采样池，不代表又执行了全库内容检查。

这个选项不验证“数据后来是否被改过”。更换或修改 LMDB 后，应先执行上述独立校验，或把 `data_prevalidated` 设为 `false` 恢复严格启动检查；自定义配置未指定此选项时默认也为 `false`。独立校验以及合并发布前校验始终保持严格，不受这个训练选项影响。长度、时基和课程兼容性仍是正确采样的必要条件，不跳过这些轻量检查。

2026-10-19 在本机完整 Combined 的 13,356 条记录上，通过正式训练器测得单进程索引加载和课程采样池准备约 6.6 秒；读取了 13,356 个长度值、13,356 个时间对象及 shape 元数据，没有读取 latent、相机或文本记录。测试在 GPU 初始化前停止，未加载模型或执行训练。这不是八进程完整启动时间保证，模型加载仍需额外时间；测试未修改数据。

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
- 训练进程先打印 `[Data]` 模式说明；默认显示 `payload checks skipped`，加载长度／时间索引并检查课程覆盖后才初始化 GPU 和模型，不再重复扫描已验收的 latent、相机和文本记录。
- `STAGE1_CKPT` 指定生成器初始化权重，不需要重新执行 Stage 1 训练。
- WandB 默认离线记录；训练日志目录由 `LOG_DIR` 指定。
- 默认每 200 个 optimizer step 保存完整断点到 `CHECKPOINT_DIR/checkpoint_model_<step>/`；其中 `model.pt` 可直接用于推理，续训还需全部 rank 状态文件与 `training_state.json`。

想先检查 GPU 训练能否启动，可以将 `--max_steps 12000` 改为 `--max_steps 20 --no_save` 试跑。确认启动正常后，再生成一个新的 `RUN_ID`，从 Stage 1 权重正式启动训练。短试跑只用于检查启动流程，不代表已经验证后期课程和回放阶段。

### 中断后的恢复

训练默认 `RESUME_FROM=none`，**执行旧命令仍从 Stage 1 权重开始新的 Stage 2 训练，不自动寻找旧实验**。不设置 `CHECKPOINT_DIR` 时会新建带时间戳和进程号的目录；自己指定输出目录时也请使用新目录，避免与旧 checkpoint 重名。

需要断点续训时，在**训练脚本**前指定上一次实验目录；这不是预处理脚本 `run_stage2_preprocessing.sh` 的参数，现有数据不需要重新预处理：

```bash
RUN_ID=$(date +%Y%m%d_%H%M%S)
mkdir -p "logs/stage2/$RUN_ID"
set -o pipefail
MASTER_ADDR=127.0.0.1 \
RESUME_FROM=/mnt/3fs/hy/home-hongyuanzhu/mingyu/MAI-WM/checkpoints/stage2/20261023_032903_auto \
LOG_DIR="logs/stage2/$RUN_ID" \
bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh \
  2>&1 | tee "logs/stage2/$RUN_ID/console.log"
```

入口只在指定实验目录内选择最新完整断点。**新 checkpoint 自动继续保存在该实验目录，不需要另外设置 `CHECKPOINT_DIR`**；日志仍可分开保存。比如从 `20261023_032903_auto/checkpoint_model_000200` 恢复，下次保存就是 `20261023_032903_auto/checkpoint_model_000400`。

恢复成功会打印完整断点路径、`Future checkpoints remain in` 和 `AdamW, RNG, EMA and data position restored`，随后从保存步数加一开始。`STAGE1_CKPT` 只用于新训练初始化，不能代替 `RESUME_FROM`；换实验用默认参数或显式 `RESUME_FROM=none`。也支持直接指定完整 checkpoint 目录或其中的 `model.pt`，但不再支持 `auto`。

完整保存包含 AdamW 一／二阶矩、优化器计数、各 rank 的 RNG、数据游标及 EMA（如果已启用）。采用先临时写入再原子发布，损坏／不完整断点不能冒充成功。SIGTERM/SIGKILL 时未保存的步骤会重做，不保证在任意指令位置即时保存。旧权重文件缺少动量与 RNG，无法补造成完整断点。

默认新训练保留原来的 TF32、算子策略、数据采样、worker 随机数、预取与课程时机，不额外强制确定性设置。通过记录采样器和 worker RNG、已提交位置及待消费队列恢复原流程，而不是改变每个样本的种子规则。已通过新旧加载流程对照和小模型双卡实际 Trainer 的连续／恢复对照，但默认 GPU 算子本身可能不确定，**不能无条件承诺所有生产运行逐位一致**。不能更改卡数、梯度累积、数据或代码后仍声称等价。

完整 1.3B 生成器的额外双卡对照也已通过：连续 4 步，与 2 步后保存、独立进程恢复再跑 2 步的权重、AdamW、EMA、RNG、数据状态及后续损失逐位一致。验证使用 `4×4` latent 空间、合成数据和简化文本编码器，并仅在测试配置中提前启用 EMA；没有修改正式训练的配置。这补充了完整参数规模的恢复验证，不能代替完整生产分辨率、八卡长跑或生成画质验证。

手动恢复时，指定路径不存在或没有合法完整保存点会立即报错。实验目录内无效完成标记或缺文件的候选会告警跳过；选中后仍需严格核对代码哈希、软件／驱动、配置、文件身份及所有 checkpoint 文件 SHA256，不匹配不会静默转为新训练。指定实验目录优于指定较早的单个 checkpoint；续训绝不覆盖已经存在的同名保存点。

数据身份检查包含文件大小／修改时间、首尾块摘要、LMDB 事务号和长度／时基索引；不把它当成全库内容哈希，也不依赖它检测刻意保留元数据的任意篡改。需要验证数据内容时仍使用独立 CPU 校验。

### 看门狗启动

本机新版看门狗及退出审计程序放在项目旁的 `../WatchingDog/`，不嵌入训练模型。`../WatchingDog/wait_stage2_training.sh` 当前已配置为强制从本次实验的 9000 步恢复：

```bash
resume_dir="/mnt/3fs/hy/home-hongyuanzhu/mingyu/MAI-WM/checkpoints/stage2/20261023_084145_auto/checkpoint_model_009000"
require_resume=1
```

在 tmux 终端内执行：

```bash
bash /mnt/3fs/hy/home-hongyuanzhu/mingyu/WatchingDog/wait_stage2_training.sh
```

恢复后第一条训练日志是 `step=9001`，W&B 的显式训练 step 同样从 9001 继续；每 200 步保存一次，因此下一次保存为原实验下的 `checkpoint_model_009200`，随后 9400、9600 等。日志新建时间戳目录，旧日志不覆盖。旧日志虽然到过 9132 步，但最后完整状态为 9000，因此未保存的 9001～9132 会重新训练。

`require_resume=1` 在开始等待及真正启动前检查指定保存点；路径为空、不存在、完成标记无效，或者显式 `RESUME_FROM=none` 都会报错，绝不退回 step 0。恢复时仍会核验完整文件 SHA256 和运行合同，不匹配也会失败。若手动选择旧保存点，后续保存遇到同名目录会拒绝覆盖。

`RESUME_FROM=/绝对路径/旧实验目录或checkpoint` 环境变量优先于脚本内的 `resume_dir`。想有意新训练，需要把 `require_resume` 改为 `0`，并清空 `resume_dir`（或设置 `RESUME_FROM=none`）；只有这个可选模式才允许无效选择告警后新建实验。直接运行项目训练脚本仍默认从头开始，不受看门狗当前配置影响。正式恢复需要整个 checkpoint 目录，不能仅拷贝 `model.pt`。

每 **60 秒**检查八张卡，仍要求没有 GPU 计算进程、每卡显存占用低于 1024 MiB、利用率不高于 5%，启动前再次确认；会显式激活 `mai`。退出信号审计和只启动一次的策略不变，不杀其他任务，不在训练失败后自动循环重启。旧会话目录下的看门狗入口保留转发到新版的兼容脚本。

### 4.1 长程连续性修正后的对照

当前版本保持记忆选择算法和现有 LMDB 不变，将训练回放改成同一轨迹的低噪声历史重建（`replay_start_sigma=0.2`、每块 4 步、无 CFG），不再从纯噪声重画历史后强行监督原视频下一块。正式推理保留已生成的干净历史（`inference_memory_sigma=0`），采样器使用 FP32 状态累加，网络仍可使用 BF16。详见 [Stage 2 设计说明](stage2_design.md#53-两块同轨迹重建回放)。

这是训练／推理行为修正，不是旧权重的自动修复。保留旧 checkpoint 与生成视频；用新的 `RUN_ID` 从相同 Stage 1 权重做对照，不覆盖旧结果，不用重做预处理。第 3000 步保存点尚未执行 124 档的优化步骤，应在该档训练之后继续评估，但不能把“训练步数更多”当作必然改善画质。

正式推理应使用 `Wan21/wan_inference.py` 的 Stage 2 分支，并保持 prompt、相机、seed 和采样参数一致。`--num_output_frames 124` 输出 493 视频帧（30.8125 秒），不是 480 帧。入口现会写同名 JSON 保存这些设置；如果在其他机器自行裁剪或使用单图初始化，需记录该额外过程，不能与原生 T2V／整块 seed 续写混为同一实验。当前单帧 I2V 限制不因连续性修正而解除。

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
