# MAI-WM

基于 Wan 2.1 T2V 1.3B 的相机条件视频世界模型，提供数据预处理、双向相机训练与长时域续写训练。

| 阶段 | 数据 | 模型输入与训练目标 |
|------|------|--------------------|
| Stage 1 | 77 个视频帧编码为 20 个隐变量帧 | 双向 PRoPE 相机条件流匹配 |
| Stage 2 | 连续长轨迹窗口，默认最多 124 个隐变量帧 | 最多 20 帧历史＋4 帧预测；补缺记忆、历史回放与约 30 秒课程 |

Stage 2 使用 **CCM（Context-Complementary Memory，补缺记忆）**，不再默认按 FOV 重叠排序。它复用已有 VAE 隐变量和 Stage 1 的全部生成器参数，**新增可训练参数为零**。方法细节见 [Stage 2 设计文档](docs/stage2_design.md)。

## 目录

```text
MAI-WM/
├── data/
│   ├── raw/
│   │   ├── Sekai/
│   │   │   ├── sekai-game-walking.zip.part_aa
│   │   │   └── sekai-game-walking.zip.part_ab
│   │   ├── sekai-game-walking/               # 配对 MP4 / NPZ，直接放在此目录
│   │   │   └── train/sekai-game-walking.csv  # 可选 caption 清单
│   │   └── DL3DV/DL3DV-10K/                 # 1K–11K / 场景 / images_8、transforms.json
│   └── processed/
│       ├── stage1/{sekai,dl3dv,combined}/data/
│       └── stage2/{sekai,dl3dv,combined}/data/
├── checkpoints/
│   ├── pretrained/Wan2.1-T2V-1.3B/
│   ├── stage1/8000/model.pt
│   └── stage2/
├── Wan21/
│   ├── configs/
│   ├── scripts/{data_preprocessing,training,inference,utils}/
│   ├── model/
│   ├── pipeline/
│   ├── wan/
│   ├── wan_trainer/
│   ├── wan_utils/
│   ├── wan_train.py
│   └── wan_inference.py
├── shared/
└── docs/
```

路径均以项目根目录为基准，不依赖特定机器。Shell 入口会自行切换到根目录；直接运行 Python 时需先进入根目录。原始数据、LMDB、权重、日志及生成视频不纳入 Git；`.gitkeep` 只保留目录结构。

`data/` 和 `checkpoints/` 按整目录忽略，避免 `git add .` 或 `git status` 递归扫描本地数据及权重。新增空目录占位文件时，只对明确的 `.gitkeep` 路径执行 `git add -f -- 路径/.gitkeep`；不要用递归的目录反忽略规则开放整个存储目录。

## 环境与权重

使用 `mai` Conda 环境：

```bash
conda activate mai
cd MAI-WM
export PYTHONPATH="$PWD/Wan21:$PWD/shared${PYTHONPATH:+:$PYTHONPATH}"
```

新环境可使用 Python 3.10 或已有的兼容运行时，按 [requirements.txt](requirements.txt) 安装依赖。当前验证环境为 Python 3.12、PyTorch 2.9.1 + CUDA 12.8、NVIDIA H200；这不代表已经覆盖其他软硬件组合。

```bash
python -m pip install -r requirements.txt
hf download Wan-AI/Wan2.1-T2V-1.3B \
  --local-dir checkpoints/pretrained/Wan2.1-T2V-1.3B
```

基础模型目录需包含配置、扩散模型权重、`Wan2.1_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth` 和 `google/umt5-xxl/` tokenizer。**Stage 1 检查点只保存生成器，不能替代文本编码器、tokenizer 和 VAE。**

Stage 2 默认从 [配置](Wan21/configs/causal_camera_memory.yaml) 中的 `checkpoints/stage1/8000/model.pt` 初始化。加载为严格匹配，缺失、额外或形状不兼容的参数都会报错，不静默退回基础模型或随机权重。也支持 `generator`、`model` 或直接 state dict 格式，以及规范化后的 FSDP/编译包装键。

## 数据预处理

### 两个阶段入口

预处理目录只保留两个 Shell 入口：

| 入口 | 工作 |
|------|------|
| [run_stage1_preprocessing.sh](Wan21/scripts/data_preprocessing/run_stage1_preprocessing.sh) | 构建短片段库，再合并选定数据集 |
| [run_stage2_preprocessing.sh](Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh) | 构建变长连续轨迹窗口，再合并并校验课程覆盖 |

**旧的 `run_build_v2_lmdb.sh` 不是 Stage 2 预处理。** 旧名称中的 V2 指 Sekai＋DL3DV 的 Stage 1 混合数据版本，合并的仍是短片段库。现在以阶段命名，避免将数据版本误认为训练阶段。

底层 [build_sekai_lmdb.py](Wan21/scripts/data_preprocessing/build_sekai_lmdb.py) 和 [build_dl3dv_lmdb.py](Wan21/scripts/data_preprocessing/build_dl3dv_lmdb.py) 服务 Stage 1；[build_long_lmdb.py](Wan21/scripts/data_preprocessing/build_long_lmdb.py) 服务 Stage 2。[merge_v2_lmdb.py](Wan21/scripts/data_preprocessing/merge_v2_lmdb.py) 是按 schema 检查的通用合并器，支持两种格式，但不允许把长、短格式混合。

激活项目 Python 环境、确认八张卡空闲后，按需要选择一个阶段：

```bash
bash Wan21/scripts/data_preprocessing/run_stage1_preprocessing.sh
bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

默认值已写入脚本：**8 卡、Sekai＋DL3DV 全量、已有 caption CSV、自动断点恢复**。首次无数据时直接开始，中断后执行同一条命令即可继续；已完成且校验匹配的源库不重新编码。Stage 2 直接使用已有 Stage 1 训练权重时，不需要先重新预处理或训练 Stage 1。

两个脚本均支持 `--help` 查看选项；日常启动不需要拼接环境变量。只想强制重做时，使用 `RESUME=0 bash ...`，详见下方恢复说明。

Stage 2 编码默认把整条视频留在 CPU，仅将当前 1／4 帧时间块传入 GPU，并保留 VAE 的跨块特征缓存；不改变 FP32 计算、视频窗口或 latent 格式，不需要额外开关。显存还包括中间特征和卷积临时空间，不能只按 VAE 权重大小估算，也不能只看 GPU 利用率。实测和升级已有断点的说明见 [启动指南](docs/stage2_launch_guide.md#25-显存与流式编码)。

### Sekai 解压与编码

支持完整 ZIP 或按字节拆分的 `sekai-game-walking.zip.part_*`。解压器直接跨分片读取，不额外拼接一份约 90 GB 的 ZIP；仅提取配对 MP4/NPZ 和 CSV。已有文件必须通过大小及 CRC 校验才会复用。

本机原始文件已完整解压，启动脚本默认不重复解压。新机器需要解压时，可设置 `EXTRACT_SEKAI=1`，也可单独运行：

```bash
python Wan21/scripts/data_preprocessing/extract_sekai.py \
  --data_root data/raw/Sekai \
  --output_dir data/raw/sekai-game-walking \
  --max_videos 0 --skip_existing
```

默认分辨率为 480×832，源库生成在对应阶段的 `sekai/data`，随后与 DL3DV 合并到 `combined/data`。默认不限制源数量；若调试时限制 `MAX_VIDEOS`，必须另设独立的临时 `OUTPUT_ROOT`，不要把小规模测试库写进正式训练路径。正式全量编码前应预留磁盘空间。

压缩分片保留在 `data/raw/Sekai/`，不要把 MP4/NPZ 再放入额外的 `extracted/` 子目录；Sekai 构建器只读取 `SEKAI_DIR` 的直接子文件。

脚本默认读取 `$SEKAI_DIR/train/sekai-game-walking.csv` 中的 `videoFile`、`caption` 列，本机已备好此清单。可用 `SEKAI_CSV` 指定另一份清单；若确实不使用 caption CSV，显式设置 `SEKAI_CSV=""`。指定的文件不存在会报错，不静默忽略。未使用 CSV 或对应 caption 为空时，构建器使用通用场景描述，不会自动生成逐视频语义标注。ZIP 内不自带这份 CSV，新机器需另行准备。

### DL3DV 与合并

DL3DV 读取解压后的 `images_8/`（或 `images/`）及 `transforms.json`，不是直接读取视频。它没有可靠的真实帧率。较短场景在后期仍作为辅助样本保留，不拉伸成 30 秒，也不全部丢弃；完整 30 秒时域由 Sekai 等真实定帧率长视频承担。

场景发现会递归扫描 `DL3DV_DIR`，所以 `data/raw/DL3DV/DL3DV-10K/<分区>/<场景>/` 可直接使用，无须搬平所有图片。每个场景必须有有效的 `transforms.json`，其中每个 `frames[].file_path` 的文件名都必须对应到同场景 `images_8/`（优先）或 `images/` 中可完整解码、尺寸一致的图片。仅有场景目录不代表解压成功；缺失 `transforms.json` 的场景甚至不会被构建器发现。无法恢复的场景应整体移到 `data/quarantine/` 等 **`DL3DV_DIR` 之外**的位置，不能只在原目录下改名为 `bad/`。

默认 Stage 2 配置的最低长度是 32 个 latent，即至少 125 张连续图片。完整但短于该长度的场景不属于损坏数据，应保留原始数据；满足 Stage 1 的长度要求时仍可用于 Stage 1，而 Stage 2 会明确记录 `trajectory too short` 并跳过。不要靠补帧、重复图片或删除中间损坏帧来满足长度要求，这会破坏原有时间与相机对齐。

ZIP 大小及 CRC 校验通过，也不代表其中的 PNG 或相机参数本身有效。若重新下载的官方 ZIP 与本地异常文件一致，应记录为上游数据缺陷；没有完整且对齐的替代来源时，隔离整个场景，不放宽解码或相机校验来掩盖错误。

本机检查的前 16 个 DL3DV 场景为 306–419 张图、77–105 个 VAE latent，均不足完整的 124 帧目标，且没有 FPS 字段。因此不能通过简单降低课程数字或重复图片解决长度差异。

```bash
# 构建两个数据集，并检查混合库能够覆盖完整课程
bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh

# 已分别构建两个数据集时，只做 CPU 合并
BUILD_DATA=0 \
  bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

Stage 1 同样支持上述数据集选择及仅合并模式。

若只需要编码 DL3DV 辅助源库，运行 `DATASETS=dl3dv bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh`。这会只构建／恢复 `dl3dv/data`，不重跑 Sekai，也不生成仅含 DL3DV 的 combined。两套源库就绪后，再用 `BUILD_DATA=0 DATASETS="sekai dl3dv" bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh` 合并并检查完整训练课程；无需再次编码。

Stage 2 Shell 固定使用单机 `127.0.0.1` rendezvous，不使用 `--standalone` 生成的主机名地址。GPU 仍负责 VAE 编码，进程间仅交换完成状态的通信改用 CPU Gloo，默认 `GLOO_SOCKET_IFNAME=lo`，避免在耗时 CPU 合并期间等待 NCCL。

| 环境变量 | 默认值 | 含义 |
|----------|--------|------|
| `DATASETS` | `sekai dl3dv` | 要构建/合并的数据集；Stage 2 单选 `dl3dv` 编码时只生成辅助源库，保留 combined |
| `NUM_GPUS` | `8` | 单节点编码进程数 |
| `CUDA_VISIBLE_DEVICES` | `0,1,2,3,4,5,6,7` | 使用的 GPU 编号；保留调用者显式设置的值 |
| `BUILD_DATA` | `1` | `0` 时仅合并已有源库；避免与 Conda 编译环境的 `BUILD` 变量冲突 |
| `RESUME` | `1` | 自动从头开始/续跑/复用；`0` 丢弃选定数据集的分片并重建 |
| `EXTRACT_SEKAI` | `0` | 构建前解压/校验 Sekai 配对文件 |
| `SEKAI_ARCHIVE_ROOT` | `data/raw/Sekai` | ZIP 分片目录 |
| `SEKAI_DIR` | `data/raw/sekai-game-walking` | MP4/NPZ 目录 |
| `SEKAI_CSV` | `$SEKAI_DIR/train/sekai-game-walking.csv` | caption CSV；显式空值表示不用 CSV |
| `DL3DV_DIR` | `data/raw/DL3DV` | 场景根目录 |
| `OUTPUT_ROOT` | `data/processed/stage1` 或 `stage2` | 对应阶段输出根目录 |
| `VAE_PATH` | `checkpoints/pretrained/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth` | VAE 权重 |
| `MAX_VIDEOS` / `MAX_SCENES` | `0` | 数据量限制，`0` 为全部 |
| `TARGET_H` / `TARGET_W` | Stage 1 为 `480` / `832`；Stage 2 从配置派生 | 编码分辨率；Stage 2 显式覆盖与训练冲突时在编码前拒绝 |
| `FRAMES_PER_CLIP` | `77` | Stage 1 片段帧数 |
| `CLIPS_PER_VIDEO` / `CLIPS_PER_SCENE` | `1` | Stage 1 每条源数据的片段数 |
| `CLIP_STRIDE` | `0` | Stage 1 起点间隔，`0` 使用构建器默认选择 |
| `CONFIG_PATH` | `Wan21/configs/causal_camera_memory.yaml` | Stage 2 预处理和训练共用的配置 |
| `TARGET_FPS` | 从配置读取，默认 `16` | Stage 2 视频采样帧率；显式覆盖必须与配置一致 |
| `TARGET_FRAMES` | `4 × max(horizon_frames) − 3`，默认 `493` | Stage 2 每个连续窗口的最大视频帧数，不能低于课程需求 |
| `MIN_LATENTS` | `memory_frames + (replay_chunks + 1) × pred_latent_size`，默认 `32` | 完整历史、回放与目标的最低长度，不能低于配置需求 |
| `MASTER_PORT` | Stage 1 `29501`、Stage 2 `29502` | 单节点 rendezvous 端口 |

两个脚本均透传额外参数给 Python 构建器。Stage 2 的分辨率也必须与训练配置 `image_or_video_shape` 的 latent 空间尺寸一致，不能只改预处理分辨率。编码和合并错误会以非零状态退出。

### 预处理断点恢复（Stage 1 / Stage 2）

三个 Python 构建器默认**自动保存并恢复断点**。每个样本的全部字段、校验和、下一任务位置在同一个 LMDB 事务中提交；跳过的坏样本也记录任务位置。SIGTERM/SIGKILL 中断后，已提交的样本不会重复编码，尚未提交的当前样本会重新处理，不通过成功条数猜测进度。

日常只需要默认的 `RESUME=1`：

| 输出状态 | 默认行为 |
|----------|----------|
| 没有断点，也没有已完成源库 | 从头处理 |
| 存在匹配的断点 | 接着处理未提交的任务 |
| 已完成且校验匹配的源库 | 复用，不重新加载 VAE |
| 输入、参数或环境不匹配；断点损坏 | 明确报错，不自动覆盖 |

确实要覆盖重做时，只需切换一个变量：

```bash
RESUME=0 bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
```

Stage 1 用法相同。`RESUME=0` 会清理选定数据集的旧 rank 分片，从头编码；原来的完整源库和合并库仍各自在新结果成功合并后才被替换。若重建中断，下次恢复默认值 `1` 续跑；继续使用 `0` 会再次从头开始。需要保留两套结果时另设 `OUTPUT_ROOT`。**不要在训练读取这些数据库期间重建或合并。**

直接调用 Python 构建器时，同样默认自动恢复；`--no-resume` 表示强制重建，`--resume` 可显式启用默认模式。没有单独的覆盖或旧分片核验开关。没有恢复信息的外部旧库不会被当成有效断点，需明确重建。

恢复会重新发现任务、完整计算所需源文件及 VAE/CSV/配置的 SHA256，并检查已保存记录的字段、数值、校验和及任务顺序。发现任务、输入哈希及断点核验均有 rank 0 进度条；大量文件和大 LMDB 的验证本身可能耗时较长。已完成的 rank 不再加载 VAE，合并失败后无需重编码；发布后若清理分片时被中断，恢复会核对并清理匹配的残留分片。Shell 最后始终根据所选源库重新生成合并库，替换过程由内部安全合并处理，不需要用户再设置一个覆盖开关。

**“与一次跑完一致”的边界：**

- 比较的是新版本在相同条件下生成的、有序 LMDB 记录及其字节内容，不是 `data.mdb` 文件本身的页布局。
- Stage 1 原有的 `seed + rank` 抽样和 Stage 2 窗口顺序保持不变。恢复不能改 `NUM_GPUS`、`--procs_per_gpu` 或采样/分片配置；更换进程数须显式重建或使用新输出目录。
- 编码启用 PyTorch 确定性算法、关闭 cuDNN benchmark 和 TF32，并为每个任务独立设定随机种子。`CUBLAS_WORKSPACE_CONFIG` 默认 `:4096:8`，也接受 `:16:8`，但恢复时必须保持原值。遇到不支持的非确定性算子会报错，不静默降级。这可能影响旧版本的数值或速度。
- 前提是处理期间源数据不被修改、解码和坏样本判定稳定、硬件/驱动/软件环境一致；已有跳过记录会保留。瞬态解码错误、外部数据修改或跨环境运行不能得到无条件的逐位保证。CPU 回归覆盖了完整键值一致性、真实进程中断和多进程合并；不能以此宣称所有 GPU/内核组合都已验证。

2026-10-16 已按要求删除本机两个阶段的旧测试 LMDB，以及上次中断的 1,787 条 Sekai 分片，共 13 个旧 LMDB 目录、约 42.27 GiB 文件；原始数据、正式模型权重和 Stage 1 训练检查点保留。正式输出路径不再混入冒烟测试记录，首次直接使用默认命令开始。

本机的环境准备和训练启动见 [Stage 2 启动指南](docs/stage2_launch_guide.md)。

断点回归默认使用小规模、内容相关的 CPU 编码替身。若同时需要运行真实 VAE 的 CPU 重加载数值检查，可显式提供权重：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MAI_TEST_VAE_PATH="$PWD/checkpoints/pretrained/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth" \
python -m unittest discover \
  -s Wan21/scripts/data_preprocessing/tests -p 'test_preprocessing_resume.py' -v
```

### 格式与数据完整性

| 字段 | Stage 1 单样本 | Stage 2 单样本 | 类型 |
|------|----------------|----------------|------|
| `latents` | `(20,16,60,104)` | `(F,16,60,104)` | fp16 |
| `prompts` | 文本 | 文本 | UTF-8 |
| `intrinsics` | `(4,)` | `(4,)` | fp32 |
| `poses` | `(20,7)` | `(F,7)` | fp32 |
| `lengths` | 无 | `(1,)`，内容为 `F` | int32 |
| `temporal` | 无 | 采样模式、源/目标 FPS、源帧数、窗口首尾索引、编码视频帧数、`source_id` | JSON |

相机约定为 OpenCV world-to-camera；内参为归一化的 `[fx,fy,cx,cy]`。DL3DV 的 OpenGL camera-to-world 会先转换。读取时对位姿做首帧对齐与平移尺度归一化；相机帧索引与 VAE 的 4 倍时间步长对齐。

**相机尺度以实际模型窗口为单位，与 Stage 1 一致。** Stage 2 先选历史/目标，再对该窗口做首相机对齐，并将全部平移除以同一个最大位移模长。普通窗口、每个回放窗口、实际冷启动前缀以及推理窗口分别处理，不能先按整条未来轨迹缩放再切片。原始 LMDB 中保存的相机不需要因此重编码。

- OpenCV 相机坐标为右 `+X`、下 `+Y`、前 `+Z`；相机中心是 `C=-Rᵀt`，不能直接把 w2c 的 `t` 当成移动方向。例如无旋转时向前移动，对应 w2c 的 `t_z` 为负。
- 只使用一个正标量缩放三个平移分量，不对各轴分别做 min-max，也不改变正负号或旋转；纯旋转/静止轨迹不会除以零。
- `w/s/a/d/u/dn` 分别对应前/后/左/右/上/下，旋转后的平移沿相机局部坐标。动作解析器保留原有每步 `0.08` 单位、旋转 `9°` 的行为，不修改 Stage 1 已有的动作约定。
- 归一化在 FP32 下完成，再转换成模型精度；修改未使用的未来相机不会改变当前窗口条件。

Wan VAE 的精确长度关系是 **`F_video = 4 × F_latent − 3`**，不是简单的四倍：

- 20 个隐变量帧解码为 77 个视频帧；
- 124 个隐变量帧解码为 493 帧，按 16 FPS 播放为 **30.8125 秒**；
- 240 个隐变量帧解码为 957 帧，按 16 FPS 播放为 **59.8125 秒**。

Sekai 先读取真实源 FPS，再按 `round(j × source_fps / video_fps)` 选择视频与相机的共同源帧索引，再按配置切成连续长窗口；不把任意长度视频挤压到固定帧数。输入长度向下裁到 VAE 可完整编码的 `4k+1`：

- 10 秒、30 FPS 的视频只得到约 40 个隐变量帧，不会被误当成接近 20 秒的轨迹；
- 超过约 30 秒的视频分成多个窗口。相邻标准窗口共享一个边界帧，最后一个完整窗口向尾部对齐，必要时增加重叠，不扔掉整个后半段；
- 不重复补帧、不插值伪造历史。源 FPS 低于目标 FPS、无效时基或检测到的可变帧率会明确报错/跳过，应先转换为合适的定帧率视频。
- DL3DV 按原图像顺序切窗，较短场景直接保留原长，`sampling=ordered_images`、`source_fps=null`；不伪造真实秒数。

默认最短轨迹 32 个隐变量帧对应 125 个输入视频帧：20 帧历史＋两块各 4 帧的回放＋4 帧目标。独立 Python 构建器仍允许显式 `--min_latents 28` 用于旧的单块回放实验；通过正式 Shell 或提供 `--training_config` 时，会检查它不能低于该配置的回放需求。

**默认目标是 30.8125 秒，不是 60 秒。** 本机 8 条 Sekai 源视频实测各为 1800 帧、约 30.0003 FPS、59.9994 秒。每条按定 16 FPS 切成两个 493 视频帧→124 latent 窗口，对应源帧范围 `[0,923]` 和 `[870,1793]`；尾部得到覆盖，没有把 60 秒压缩播放成 30 秒。窗口首尾真实时间差约 30.7664 秒，解码播放时长为 30.8125 秒；首尾时间差不包含最后一帧的显示时长。

`MAX_VIDEOS` 限制原始视频数，不是切窗后的记录数。多个窗口保留共同 `source_id`，必须放在相同数据划分中；不同输入文件若仍来自同一场景/原视频，也应继续按更高层级分组，防止重叠与邻接片段泄漏到验证集。

60 秒只作为可选后续扩展：将课程改为 `[32,64,124,240]`、步数边界 `[0,1000,3000,6000]`，预处理会自动派生 957 帧窗口，对应 59.8125 秒播放。若要求**严格不少于 60 秒**且仍每块 4 latent，则需 `244` latent / 973 视频帧 / 60.8125 秒及足够长的真实源视频；现有约 60 秒片段不足这一档，不能靠重复帧或只改课程数字绕过校验。

损坏视频、缺失图片/NPZ、无效相机、短轨迹等会打印 `[skip] 路径: 原因` 并跳过整条样本，不补造相机或拼接剩余帧。模型加载、CUDA、磁盘错误不会伪装成坏样本。全部样本无效时失败退出。

合并器校验字段、形状、逐记录长度、时基元数据及完成标记。Stage 2 正式合并还会在发布前检查配置对应的空间尺寸、采样 FPS 和每一档 horizon 的可用轨迹；失败时保留原合并目标。中断后的完整分片可使用 [merge_sekai_ranks.py](Wan21/scripts/data_preprocessing/merge_sekai_ranks.py) 离线合并，该工具也支持 DL3DV 和长轨迹格式。

缺少 `temporal` 字段的旧 Stage 2 LMDB 需要重建，训练不会根据隐变量数量猜测原视频时长。仅检查已有数据不需要 GPU：

```bash
python -m wan_utils.stage2_data \
  --data_path data/processed/stage2/combined/data \
  --training_config Wan21/configs/causal_camera_memory.yaml \
  --check_records
```

常规预检检查训练配置、每条记录的字节数、相机有效性及课程覆盖；`--check_records` 额外逐条读取隐变量，检查 NaN/Inf。大数据集建议在正式训练前做一次完整 CPU 检查，而不是到随机采中坏记录后才浪费训练。训练模块导入不再提前初始化 CUDA，参数校验先于模型加载；纯 latent 的 Stage 2 训练不加载未使用的 VAE。

Stage 2 的 [CameraMemoryLMDBDataset](Wan21/wan_utils/dataset.py) 对单库和分片库均默认开启 LMDB 预读，训练初始化、实际取样、合并后的课程校验和独立 CPU 校验使用相同设置，无需新增启动参数。`buffers=True` 只避免 Python 数据复制，py-lmdb 仍可能触及大 value 的全部页面，因此元数据扫描也需要预读。此调整不改变样本数值、采样或校验规则，不需要重新预处理已有数据；预读使用 CPU 文件缓存，不增加 GPU 显存占用。全量预检仍需读取数据，耗时取决于存储吞吐和并发读者数。

正式 Stage 2 [训练配置](Wan21/configs/causal_camera_memory.yaml)默认设置 `data_prevalidated: true`，用于已完成合并校验且未被修改的 Combined：训练启动只读取 shape、逐条 `lengths` 和 `temporal`，不再重复扫描 latent、相机或文本记录。长度／时间索引用于课程采样，仍会检查其格式和课程配置兼容性；训练取样、损失及输出不变。启动日志会明确显示 `payload checks skipped`，这不是自动的完整性认证。更换或修改数据后，应先独立校验，或把此配置设为 `false`；未设置该选项时默认为 `false`。数据集 API 保持严格初始化默认值，独立校验和合并发布前校验始终检查记录，不受训练选项影响。

校验报告分别列出每档的完整时域池和辅助池。仅证明某一档有可用数据不代表训练规模足够，正式实验仍需更多独立场景与长轨迹。

当前已构建的验证子集包含 8 条 Sekai 来源切出的 16 个窗口，以及 8 个真实 DL3DV 场景，共 24 条记录：

| 课程 horizon | 完整池 | 辅助池 |
|--------------|--------|--------|
| 32 | 24 | 0 |
| 64 | 24 | 0 |
| 124 | 16 个定帧率视频窗口 | 8 个 DL3DV 场景 |

Sekai 每个窗口为 `(124,16,60,104)`；DL3DV 保存 77–90 个真实 latent，训练按块对齐后有效 horizon 为 76–88。没有为短场景重复帧或创建伪造的长样本。

## 训练

### Stage 1

```bash
bash Wan21/scripts/training/run_stage1_bidirectional_camera_v2.sh
```

配置：[bidirectional_camera_v2.yaml](Wan21/configs/bidirectional_camera_v2.yaml)。默认 8 卡、每卡 batch size 2、学习率 `2e-6`。已有 Stage 1 权重无需重训。

### Stage 2：补缺记忆与长程课程

**检索原则：寻找当前上下文缺少的历史，而不是再找一份相似画面。**

1. 每个 4 帧历史块由已有 VAE 隐变量的时间均值、首尾差和 4×4 空间池化得到 512 维描述符，不增加视觉编码器。
2. 固定保留首块与最近 8 帧；其余 8 帧按“相对已选上下文的条件残差 × 弱相机距离先验”贪心选择。先验不估计视锥交集。
3. CPU 档案最多 16 块，按留一条件残差淘汰冗余块，首块不淘汰。加最近两块最多存 72 帧，480×832 下隐变量载荷约 **13.71 MiB**，不随生成时长增长。
4. 历史前缀内部保留双向注意力；预测块读取历史和本块，但历史不能读取预测块。充分复用 Stage 1 的双向能力，损失仅作用于当前预测块。
5. 低噪声历史增强保留细节；起始块保持干净。15% 的训练批次使用 0/4/8/12/16 帧短前缀，覆盖推理冷启动。
6. 逐步启用两块**同轨迹重建回放**：仅对目标之前的真实历史块轻度加噪，从实际 `sigma=0.2` 用当前生成器重建，按原帧号写回后续上下文并停止梯度。不再从纯噪声重画历史后强行配对原视频的下一块，避免场景已漂移的历史与真实目标相互冲突；不改变记忆选择。

这里的容量仅指记忆库，不包含模型、注意力激活、输入相机轨迹和用于输出的 CPU 视频。在线检索只扫描有界档案；训练读取一个随机时间点时，需要重放此前的入库过程。

默认课程如下，步数按 **optimizer step** 计：

| 步数 | 可采样轨迹前缀上限 | 目的 |
|------|--------------------|------|
| 0–999 | 32 隐变量帧，7.8125 秒播放 | 适应续写掩码与低噪声记忆 |
| 1000–2999 | 64 帧，15.8125 秒播放 | 开始回放，逐渐接触模型自身误差 |
| 3000 起 | 124 帧，30.8125 秒播放 | 重点学习约 30 秒续写与长间隔回访 |

训练在加载模型/CUDA 初始化前检查完整课程的数据覆盖，并区分两类样本：

- **完整时域池：** 轨迹长度至少达到当前 horizon；最后一档额外要求有真实视频时基。
- **辅助池：** 满足至少 32 帧的记忆＋回放需求，但不足当前完整时域或没有真实秒数的轨迹。有效 horizon 显式取 `4 × floor(min(F,H)/4)`，不填充、不拉伸。

两池都非空时，每个数据并行 rank 按 **完整/辅助 1:1 交替**取样，交替计数跨 epoch 延续；辅助池为空则全部使用完整池。默认每卡 batch 1、累积 2，非冷启动 optimizer step 恰好包含一批完整样本和一批辅助样本。最后一档因此保留至少一半完整 30 秒样本，而不是被数量更多的短场景淹没；15% 冷启动批次仍按冷启动协议训练。

每条训练数据带有 `requested_horizon`、`effective_horizon`、`timed_video`，日志增加 `effective_horizon_mean` 和 `timed_full_horizon_fraction`，短数据不再静默冒充长课程。各 rank 的迭代数保持一致。长视频过少会被重复抽取，仍需扩充真实长轨迹。

默认 `horizon_tail_probability: 0.5`：非冷启动目标有一半概率从**实际可用 horizon**的最后四分之一采样，其余从完整合法区间采样。完整 124 档的尾段目标起点为第 96–120 latent 帧（约 24–30 秒）。历史召回只读取目标之前的帧，两块回放仍与目标严格对齐。

回放条件概率从第 1000 步开始，在 2000 步内增至 0.25；冷启动批次不回放。每次回放两块，每块默认 4 次局部重建去噪，`replay_start_sigma: 0.2` 是时间偏移之后的实际噪声强度。回放不使用文本 CFG；它是有真实历史锚定的扰动重建，不是低步数纯噪声视频采样。正式推理仍为 30 步并使用配置的文本 CFG。

一次回放需要 `2×4=8` 个无梯度生成器前向，而不是旧方案的 `2×8×2=32` 次；课程充分启用后，平均每个 microbatch 额外约 1.7 次前向（此前为 6.8）。这只是回放前向次数减少 75%，不是完整训练速度提升四倍；应测量实际吞吐。更早的档案仍来自真实轨迹，不能称为完整 on-policy Self Forcing。

```bash
bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh

# 覆盖初始化权重，或设置有限训练预算
STAGE1_CKPT=checkpoints/stage1/8000/model.pt \
  bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh --max_steps 12000
```

配置：[causal_camera_memory.yaml](Wan21/configs/causal_camera_memory.yaml)。默认 8 卡、每卡 batch size 1、梯度累积 2 次：

```text
effective_batch = batch_size × 数据并行卡数 × grad_accum_steps = 1 × 8 × 2 = 16
```

入口核对它与 `total_batch_size` 一致，不再把名义 batch size 当成实际批量。少卡运行时应同步修改配置；例如单卡、每卡 1、累积 16 才对应总批量 16。Stage 2 当前支持数据并行，`sp_size=1`。

训练脚本支持 `CONFIG_PATH`、`STAGE1_CKPT`、`CHECKPOINT_DIR`、`LOG_DIR`、`NUM_GPUS_PER_NODE`、`RESUME_FROM` 及多节点相关环境变量，额外命令行参数会传给训练入口。新训练的初始化权重默认遵循配置中的 `generator_ckpt`，只有显式设置 `STAGE1_CKPT` 时才覆盖。默认日志离线存于 `logs/stage2/`。

### Stage 2 完整断点续训

默认每 **200 个 optimizer step**（配置 `log_iters: 200`）保存一次完整断点；梯度累积已经计入一步。每个 `checkpoint_model_<step>/` 目录包含：

- `model.pt`：完整生成器、步数和配置，若 EMA 已启用也包含完整 EMA 权重，保持推理加载接口兼容。
- `rank_00000.pt` 等：各 rank 的 AdamW 状态（包括一、二阶矩和优化器计数）、Python／NumPy／Torch CPU／本卡 CUDA RNG、下一 microbatch 位置，以及该 rank 的 EMA 状态。
- `training_state.json`：全部文件的大小与 SHA256、完成标记、代码／数据／配置／运行环境合同。

当前使用 BF16，没有 GradScaler；学习率恒定，没有独立 LR scheduler。优化器保存的是实际参数组与当前学习率，不通过重新初始化动量伪装续训。

所有文件先写入独立 `.checkpoint-*.incomplete/`，各 rank 完成写入、同步和校验后才原子发布整个目录。半写入目录不会成为恢复候选；不覆盖之前的完整断点。`model.pt` 可以单独用于推理，**恢复训练必须保留整个目录及全部 rank 文件**。完整状态约为纯模型权重的三倍（EMA 激活后更大），当前不自动删除旧断点，请留足磁盘。

```bash
# 默认：从 Stage 1 权重开始新的 Stage 2 实验，不搜索旧断点
bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh

# 明确从以前的实验目录恢复，新 checkpoint 仍保存到 previous_run 下
RESUME_FROM=checkpoints/stage2/previous_run \
  bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh

# 新实验也可自行指定新的输出目录，不删除旧结果
RESUME_FROM=none CHECKPOINT_DIR=checkpoints/stage2/new_experiment \
  bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh
```

`RESUME_FROM` 默认 `none`，未指定输出目录时新建带时间戳和进程号的实验目录。显式传入实验目录，只在该目录内选择步数最大的完整断点；也可指定某个完整 checkpoint 目录或其中的 `model.pt`。恢复时输出目录自动固定为该 checkpoint 所属实验目录，不需要再设置 `CHECKPOINT_DIR`；例如从 `previous_run/checkpoint_model_000200` 恢复后，下一次完整保存是 `previous_run/checkpoint_model_000400`。日志可以使用新的目录。不再支持 `auto`，也不会跨实验查找。

查找实验目录时会告警并跳过缺文件、大小不符或完成标记无效的候选。手动指定的路径不存在、没有合法保存点，或者选中的断点校验和／合同不匹配，都会明确报错，不会把恢复请求伪装成新训练。旧版本仅保存权重的文件不能恢复优化器与数据位置，只能作为新的初始化权重。优先指定实验目录以选择最新保存点；若人为指定更早的断点，后续保存遇到已有同名 checkpoint 会报错而不是覆盖。

新训练保留原来的采样顺序、worker 随机窗口、预取和课程取值时机，不改成按样本重新设种子或提前预测 optimizer step。保存时记录采样器 RNG、已提交游标、尚未训练的预取索引及各 worker 的 RNG；恢复先重建该队列，再继续原随机流。保存本身也会还原主进程 RNG，不改变后续训练随机数。梯度累积、损失、回放、记忆选择及优化器设置不变。

为了保持旧命令的新训练行为，**不额外强制确定性算法，不关闭原有 TF32，也不强制 cuBLAS workspace 配置**。完整状态恢复要求相同硬件、驱动、软件、rank 数／分片布局、配置与不变数据；默认 GPU 算子自身仍可能不确定，因此不能无条件保证逐位相同，更不能保证跨机器／跨版本完全一致。旧版本运行的随机序列也不能靠新代码追溯恢复。

已验证 CPU 下新旧加载流程的批次、损失、权重、优化器和 RNG 一致，覆盖多 worker、预取、课程切换、跨 epoch 及真实 SIGTERM／SIGKILL 后恢复。实际双卡 Stage 2 Trainer、PRoPE、FlexAttention、配对回放和 pinned-memory 数据加载的小模型恢复对照也已通过。

另已用完整 1.3B Stage 1 生成器权重补测双卡恢复：连续训练 4 步，与训练 2 步、保存、退出进程、重新加载后再训练 2 步对照；完整权重、各 rank 的 AdamW、启用的 EMA、RNG、数据状态及后续损失逐位一致。该测试将 EMA 提前到第 1 步启用，仅修改测试配置，不改变正式训练的 EMA 设置。测试使用 `4×4` latent 空间、合成数据和简化文本编码器，覆盖 pinned-memory 数据加载及 32／64／124 课程切换；不是完整生产分辨率八卡长跑或长视频质量验收，也不能推广为所有 GPU 算子的无条件数值保证。

为了不重新读取整个 LMDB，恢复核验数据路径、大小、修改时间、LMDB 事务号、首尾块摘要及长度／时基索引；**这不是对 236 GiB 全部 payload 的重算哈希**，数据保持不变仍是必要前提。保存的 checkpoint 文件自身会完整计算并核对 SHA256。

突然在 step 612 被终止，只能恢复最后完整的 step 600 并重做 601 起的步骤；若在写 600 时被杀，则回到 400。保存间隔 200 不代表能够恢复尚未落盘的瞬间。当前没有在任意 SIGTERM 处理器中强行执行 FSDP 集合保存，避免部分 rank 已退出时死锁。`max_steps` 仍默认 0（不限步数）；恢复时使用累计步数，不重置课程或回放进度。

本机外部看门狗位于 `../WatchingDog/wait_stage2_training.sh`，顶部 `resume_dir=""` 默认新训练；仅填写旧实验目录时才尝试恢复。未填写时直接新建实验；路径不存在或没有合法完整保存点时，告警后新建实验，不搜索其他实验。已选中断点的校验和／合同错误仍会终止训练，不能静默丢弃状态。每分钟等八卡空闲、激活 `mai`、信号审计及只启动一次的策略不变；具体命令见 [启动指南](docs/stage2_launch_guide.md#看门狗启动)。

## 推理与日志

Stage 1：

```bash
CHECKPOINT_PATH=checkpoints/stage1/8000/model.pt \
  bash Wan21/scripts/inference/run_infer_bidirectional_camera.sh
```

Stage 2 使用独立的有界记忆推理路径，而不是旧的仅 KV-cache 滚动路径：

```bash
python Wan21/wan_inference.py \
  --config_path Wan21/configs/causal_camera_memory.yaml \
  --checkpoint_path checkpoints/stage2/checkpoint_model_012000/model.pt \
  --data_path Wan21/prompts/demos.txt \
  --output_folder outputs/stage2 \
  --num_output_frames 124 \
  --trajectory 'w*123' \
  --intrinsics '0.5,0.8888889,0.5,0.5'
```

`--num_output_frames` 表示**隐变量帧数**，需为 4 的倍数；相机轨迹必须提供同样数量的位姿。Stage 2 按每个实际历史＋目标窗口归一化，不根据未使用的后续控制改变当前尺度。流水线逐块生成、在线入库，并连续使用 VAE 解码缓存，避免每个 chunk 重置 VAE 带来的时间接缝；输出隐变量与像素放在 CPU，模型窗口最多 24 帧。当前 CLI 不支持 Stage 2 单图 I2V；Python 流水线可接受整块对齐的已有视频隐变量作为 seed。

默认推理保持已生成历史不变（`inference_memory_sigma: 0.0`），不在每个新块重新给历史图像加噪；训练仍保留低噪声增强和干净历史样本。Euler 状态、步长累加及 CFG 运算使用 FP32，仅网络输入使用模型精度，避免 BF16 多个小步更新被舍入吞掉。推理会写同名 JSON，记录 checkpoint、采样设置、实际帧数、相机输入和记忆帧索引。比较不同 checkpoint 时应保留该文件；124 latent 对应 493 帧，而不是任意裁剪／重复成 480 帧。

这次修改不更换记忆库、检索分数或预处理格式，不需要重新生成 LMDB。旧 Stage 2 权重仍能严格加载，但已经学到的场景跳变不会因推理代码更新自动消失；应保留旧权重作对照，从同一 Stage 1 权重开始受控训练比较。第 3000 个更新结束时尚未完成 124 档训练，不能将该 checkpoint 当作已经训练过长课程的证据。

使用 `--trajectory_npz` 时，Stage 2 默认读取同名 MP4 的源 FPS，并按与预处理相同的时间网格选取位姿，不再把整段 NPZ 均匀挤压到输出长度。没有配对 MP4 时必须显式提供 `--trajectory_source_fps`；可用 `--trajectory_start_frame` 选择源帧起点。未指定 `--intrinsics` 时自动读取该 NPZ 的内参；位姿不足会报错，不重复补齐。输出分辨率取自配置的 latent 空间尺寸。

使用 `memory_strategy: fov` 或 `recent` 可运行相同训练/推理协议下的检索消融。FOV 对照需要扫描历史，并不具备 CCM 的有界检索成本。`--use_ema` 只在检查点确实包含 EMA 时使用，缺失会明确报错。

已有检查点扫描和离线曲线入口保持可用：

```bash
bash Wan21/scripts/inference/run_stage1_ckpt_sweep.sh
mkdir -p outputs
python Wan21/scripts/training/plot_offline_loss.py \
  --out outputs/loss_curve.png --csv outputs/loss_curve.csv
```

扫描默认使用 8 卡；绘图默认读取 `logs/*/wandb/offline-run-*`，也可用 `--run-dir` 指定历史日志。

## 实验设计与判据

目标是 **30 秒以上持续生成，并在离开后回访时保持场景一致**。固定窗口只能解决计算增长，不能单独保证画面不崩坏。条件残差和核岭回归本身不是新数学；这里的研究假设是它们与已有 VAE 表征、有界在线管理和历史回放的组合优于单纯视野召回。不能在质量实验前声称已经超过 WorldPlay 或具有首创性。

### 对照组

所有组从同一个 Stage 1 检查点初始化，使用相同数据划分、分辨率、训练预算、种子、20＋4 窗口和正式采样步数：

| 组别 | 检索策略 | 回放 | 主要比较 |
|------|----------|------|----------|
| A | `recent` | `replay_probability: 0` | 仅局部时间上下文 |
| B | `fov` | `replay_probability: 0` | FOV 检索对照；不是复现完整 WorldPlay |
| C | `complementary` | `replay_probability: 0` | 单独评估补缺检索 |
| D | `complementary` | 默认两块回放 | 完整方案 |
| E | 与 D 相同，`memory_bank_capacity: 8/16/32` | 相同 | 存储、速度与一致性权衡 |
| F | 与 D 相同，固定短 horizon／默认递增 horizon | 相同 | 隔离长程课程的贡献 |

另做历史噪声消融：训练的 `memory_sigma_max`、`recent_sigma_max` 置零，与默认低噪声增强设置对比。推理默认已保持干净历史。不要把不同训练／推理噪声设置下的差异直接归因于记忆机制。

### 评估协议

- 按**场景/原始源视频**划分训练与验证，不能把同一长视频的邻接片段分到两侧。当前 8 条预处理轨迹是连通性验证子集，不是独立质量测试集。
- 固定直行、转身回看、闭环回访、长时间离开后返回四类相机轨迹，至少 3 个种子；主实验评估约 8/16/30 秒档位，60 秒仅作为额外外推实验，不是默认训练覆盖的质量承诺。
- 报告完整序列及最后 10 秒的画质、运动稳定性、跨块接缝和逐时间段退化曲线；整体均值不能掩盖尾部崩坏。
- 对近似相同位姿的回访配对评估 DINO/LPIPS 等感知一致性，并结合相机跟随指标。LPIPS 只能用于对齐或近似同视角配对，不能直接惩罚任意不同视角。
- 单独报告长时段失效比例、置信区间，以及盲评中的纹理漂移、重复结构、物体遗失。持续正常运动与退化为静态画面应分开统计。
- 系统侧记录 GPU 峰值、CPU 记忆库字节数、单次检索延迟、每块生成时间和回放训练开销，不能把检索加速等同于端到端生成加速。

建议在正式训练前锁定 124 latent / 30.8125 秒验收集（例如 64 条控制轨迹×3 个种子，共 192 条序列）及以下**目标阈值**：严重失效比例不超过 5%，其 95% Wilson 置信区间上界不超过 10%；末 10 秒的盲评画质相对首 10 秒下降不超过 10%；回访一致性相对 A/B 的改进在配对 bootstrap 置信区间内不跨零。严重失效可定义为连续至少 1 秒的不可辨认结构/纹理崩塌，或移动控制下连续至少 2 秒的非预期冻结，由两名标注者独立判定并复核分歧。这些是预注册验收目标，**不是已经取得的结果**。

只有当 30.8125 秒档位在预先固定的验证集上显著优于局部/FOV 对照，且尾部指标和盲评没有明显退化，才有依据支持“30 秒稳定”的结论。若不满足，应延长对应课程阶段或增加回放去噪步数，而不是先扩大到 60 秒或放宽验收指标。两块截断回放不能替代完整长序列质量评估。

## 验证边界

现有 CPU 回归测试：

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
  python -m unittest discover \
    -s Wan21/scripts/data_preprocessing/tests -p 'test_*.py' -v
```

训练连通性检查与长循环形状检查不等于记忆有效性实验，也不证明 30 秒视觉质量。正式实验必须使用经过充分 Stage 2 训练的模型；基础依赖和真实预处理数据应保留，临时测试脚本、配置及测试模型不应混入项目。

### 本机已完成的工程验证

2026-10-14，使用 `mai` 环境和真实 Stage 1 第 8000 步检查点：

| 检查 | 结果 |
|------|------|
| Stage 1 初始化 | 885 个权重张量严格匹配，全部有限值；未用随机模型替代 |
| 数据 | 8 条真实 Sekai 来源→16 个 124-latent 窗口；8 个真实 DL3DV 场景→77–90 latent；8 卡编码后合并为 24 条记录 |
| CPU 回归 | 2026-10-15 扩展到 61 项预处理/时基/课程/相机/训练模式回归，全部通过；此前 13 项临时记忆/相机检查也通过 |
| 真实 8 卡训练 | 480×832、每卡 1、累积 2、总 batch 16，完成两个 optimizer step |
| 课程与回放扩展路径 | 默认课程改为 30 秒之前，已验证 horizon 32→240 切换及两块回放；这不是当前默认课程 |
| 当前 30 秒混合训练 | 在第 3000 步等价位置用真实 Stage 1 权重运行 8 卡、480×832、累积 2；loss 0.254434、梯度范数 2.052638、有效 horizon 均值 103、完整定时长样本比例 0.50，所有 rank 的权重均有更新 |
| 损失与梯度 | 两步 loss 为 0.258379、0.375623；梯度范数为 2.119618、4.017914，均有限 |
| 保存与重新加载 | 保存第 2 步检查点并严格重新加载；885 个张量均发生更新，形状保持兼容 |
| 冷启动/常规/回放 | 真模型分别完成 0/8/16 帧前缀、完整记忆和两块回放的反向更新；历史输出无直接损失梯度 |
| 因果隔离 | 改变预测块输入，不改变真实 Transformer 的历史输出 |
| 长循环与 VAE | 低分辨率 64×96、2 步采样运行 124 个隐变量帧，连续解码为 493 帧；窗口最多 24，记忆库最多 72；视频 seed 续写与缓存重置通过 |
| 融合注意力 | 20 次跨前缀/梯度模式调用使用 4 张编译图；480×832 对应的 37,504 padded token 前反向算子峰值约 1.51 GiB，未回退到完整分数矩阵 |
| 正式推理 CLI | 使用默认 30 步采样和 CFG 8，完成 480×832 的 8 latent→29 帧 MP4；重新解码核对 29 帧、16 FPS |

早期八卡连通性测试将课程边界提前、回放去噪降为 2 步，并关闭 CFG，以覆盖完整控制流；当时混合数据验证关闭冷启动和回放，专门核对长/短 1:1、真实梯度累积与权重更新。当前正式配置为渐进课程、15% 冷启动、4 步同轨迹重建回放和 30 步推理。注意力算子峰值不是完整训练显存，低分辨率长循环也不是 30 秒画质测试。

上述临时脚本、配置、两步训练检查点、测试视频和专用编译缓存已清理。那次测试使用的真实数据 LMDB 也已于 2026-10-16 清理；原始 Stage 1 检查点和正式基础模型依赖保留。没有保留随机初始化的替代模型，也没有启动持续运行的正式训练。

### Stage 2 低成本代码审查（2026-10-15）

- 修复长轨迹归一化带来的尺度偏移和未来控制依赖：实测相同前 20 帧，原 Stage 2 最大位移约为 0.189，而 Stage 1 为 1；修正后同窗口两者数值差约 `6e-8`。
- 普通、回放、冷启动和推理相机条件统一；方向、转向后局部平移、纯旋转及不使用未来相机的回归检查通过。
- 修复 NPZ 推理的时间压缩与默认内参不匹配，使用相同采样时基；修复配置错误延后到 GPU 编码/模型加载后才失败的问题。
- 修复启动脚本默认参数覆盖配置内初始化权重的问题；未显式提供 `STAGE1_CKPT` 时遵循 `generator_ckpt`。
- 预检能拒绝缺失/截断记录，支持完整隐变量内容检查；已有源库不会仅因混合库不存在就被重新编码。当前入口默认校验后复用，强制重建统一使用 `RESUME=0`。
- 回放的三个记忆窗口复用一次历史 bank 构造；不用的回放/冷启动张量不搬到 GPU。该优化降低数据准备与传输开销，不改变回放需要额外生成器前向的事实。
- 单独使用空闲 GPU、真实 Stage 1 生成器和低分辨率 latent 完成两次梯度累积，覆盖 BF16 PRoPE、FP32 相机归一化、冷启动与两块回放反向；SGD 测试更新可测，allocator 峰值约 16.72 GiB。文本条件为测试张量，未重复加载大文本编码器；这不是完整分辨率/AdamW 的显存上限，也不是画质实验。

那次检查的 61 项 CPU 回归和当时 24 条真实 Stage 2 测试记录的完整 CPU 内容校验通过；没有重新编码数据、修改 Stage 1 权重或启动八卡长训练。临时 GPU 检查脚本和专用编译缓存已清理，正式回归测试保留。默认回放是两块截断回放，不是完整 30 秒自由 rollout。那时生成的旧 checkpoint 仅含权重；当前完整续训格式另见上文，不能将旧文件补造成完整状态。正式训练应使用明确的步数预算和独立输出目录，不能以代码连通性验证替代长期质量实验。

一次同机单 CPU 线程局部计时中，在同一条真实轨迹的帧号 236（从 0 计）查询、20 帧召回预算下，CCM 检索中位数约 0.53 ms，本项目原有 20,000 点 FOV 实现约 645 ms；在线入库另约 2 ms。该结果只比较本地检索实现，不代表 WorldPlay 官方系统性能或整模型生成加速。

## 参考

- [Wan 2.1 官方模型](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)
- [HY-WorldPlay 官方代码与说明](https://github.com/Tencent-Hunyuan/HY-WorldPlay)
- [WorldPlay 论文](https://arxiv.org/abs/2512.14614)
