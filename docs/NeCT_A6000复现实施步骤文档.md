# NeCT 论文复现实施步骤

适用环境为同一台 Linux 服务器上的 **两张 NVIDIA RTX A6000（每张 48 GB）**。从第 2 节依次执行。第 4.1–4.5 节覆盖官方数据下载、静态与动态短跑、两卡分别训练，以及生成可核验的结果。第 4.6 节生成 Stag Beetle 的静态对照。论文正式结果使用单张 A100 或 H100。 [论文及补充材料](https://doi.org/10.1038/s42005-025-02249-0) · [RTX A6000 规格](https://www.nvidia.com/en-us/products/workstations/rtx-a6000/)

重建流程有明确的输出检查。逐图复现还取决于是否取得 Fig. 3 对应真值、Fig. 4–5 的原始时间基准及 ROI，以及 Fig. 2 的原版 NAF 对照设置。各小节给出可执行的结果检查和缺件时的记录方式。

更新日期为 2026-12-02。

在 `radiation-ssh-container` 上复现时，先按[容器运行环境说明](NeCT_容器运行环境.md)激活 `nect-repro`，然后执行第 4.1 节的静态 Demo。环境说明记录了此容器的路径、离线安装和结果验证方式。

| 项目 | 说明 |
| --- | --- |
| 目标论文 | *Implicit neural representation for fast 4D computed tomography of multiphase flow in porous media*，Communications Physics 8, 339 (2025) |
| 执行用仓库 | [Szymka/nect](https://github.com/Szymka/nect)，本文核对提交 `15d19832a33bbd817a12901d3f27865ef388fa5a` |
| 上游参考 | [haakonnese/nect v1.0.0](https://github.com/haakonnese/nect/releases/tag/v1.0.0)，对应提交 `348f6f5` |
| 复现交付 | 源码和依赖版本、训练配置和日志、权重、指定时刻的体数据及图表对照 |
| 迁移准备 | 沿训练链路定位几何、射线、编码、投影积分与导出接口，形成 SMILE 适配方案 |

## 当前复现记录

以下结果截至 **2026-12-02 15:05（北京时间）**。运行容器为 `radiation-ssh-container`，项目目录为 `/workspace/smile/code/nect`，实际运行提交为 `113b71b01c62bc88a15d74c4dae4b79f6a2654a8`。表中运行目录均位于 `/workspace/smile/.nect-repro-runs/` 下。

| 对应步骤 | 状态 | 实测结果与产物 |
| --- | --- | --- |
| §2、§3 环境与构建 | 已验收 | 两张 RTX A6000，驱动 `570.133.20`，GPU 间拓扑为 `NODE`。独立环境 `nect-repro` 使用 Python `3.11.12`、PyTorch `2.7.0+cu128`、CUDA Toolkit `12.8.61`、Lightning `2.5.2` 和 tiny-cuda-nn `2.0`。NeCT 采样扩展和 tiny-cuda-nn 均通过导入验证，`pip check` 通过。版本与激活方式见[容器运行环境说明](NeCT_容器运行环境.md)。 |
| §4.1 Carp 静态 Demo | 已验收 | 在 GPU 1 上用官方 49 张投影完成 52 轮，耗时 `66.447 s`。显式设定 `points_per_batch=1_000_000`。`carp.SW46cn/carp.png` 已读回验证，尺寸为 `256 × 512`。同目录保存日志、依赖和运行脚本。 |
| §4.2 动态数据准备 | 已验收 | `SimulatedFluidInvasion.zip` 为 `2,654,661,486` 字节，MD5 为 `511ec75816e85784802a0d0b9a798611`，与 Zenodo 一致。`nect/data/SimulatedFluidInvasion/` 内的 `projections.npy` 为 `625 × 740 × 1483` 的 `float64` 数组，投影值均为有限值，与 `geometry.yaml` 的 625 个角度匹配。NeCT 按默认规则在 `[0, 1]` 生成等距时间坐标。校验记录为 `nect/data/.archives/SimulatedFluidInvasion.verified.json`。 |
| §4.3、§4.4 单卡动态短跑和导出 | 已验收 | `simulated-dynamic-smoke.cBqumX/` 在 GPU 1 上完成 1 轮，退出码为 `0`。625 条 L1 loss 均为有限值，首末值为 `0.45436`、`0.03526`。`last.ckpt` 已读回并确认完成 1 轮。`T0.8-stride4.tiff` 已通过 `tifffile` 读回验证，`ZYX` 尺寸为 `64 × 128 × 128`。A6000 上使用 `CutlassMLP` 并保留 128 个神经元。路径与指标见同目录的 `result.json`。 |
| §4.4、§4.5 Fig. 3 参考真值 | 已验收 | 作者发布的 `SimulatedPorousMedia.zip` 通过官方 MD5 `06b542e79f6cb06bcd15f4963500cdcf` 校验，内含 `geometry.yaml` 与训练几何逐字节一致。按发布版 `get_phantom(0.8, scaled=True)` 的数值规则与 `np.rot90(..., axes=(1, 2))` 生成 `255 × 511 × 511` 的 `float32` 对照体。正式运行目录内的 `sim-gt-t08.npy` 已通过 SHA-256 核验，来源和哈希见 `reference/result.json`。 [作者数据](https://zenodo.org/records/16448474) · [作者代码](https://zenodo.org/records/16461048) |
| §4.4、§4.5 Fig. 3 正式训练 | 运行中 | 正式目录为 `simulated-fig3.qW97jl/`。GPU 1 通过 `nohup` 启动，PID 为 `622706`。`epochs: 4x` 对应 468 轮，已完成 6 轮并进入第 7 轮，探测器降采样因子已降到 `1`。TensorBoard 最新记录为 step `3754`、loss `0.01645`。首个约 `21.3 GB` 的 checkpoint 已读回验证，当前目录保留两代 checkpoint。最终全分辨率导出和图级误差仍待训练结束后生成。 |

Fig. 3 的 `5_000_000` 和 `3_000_000` 批量尝试分别在 `simulated-fig3.leiXc6/` 和 `simulated-fig3.M3HSrm/` 留有失败日志。当前正式配置采用 `points_per_batch=2_000_000` 和 `CutlassMLP`，启用 PyTorch 可扩展显存段，并在可用显存较低时释放闲置缓存。首个定时 checkpoint 间隔为 `300 s`，之后为 `900 s`。实际参数、预检、依赖、输入哈希和启动命令分别记录于 `sim-fig3.yaml`、`preflight.json`、`dependencies.txt`、`input-sha256.txt` 和 `training-command.txt`。首个可续跑 checkpoint 的核验见 `first-checkpoint.json`。

## 1. 复现目标与验收范围

NeCT 用隐式神经表示将坐标映射为局部衰减系数。静态重建学习 μ(x,y,z)，动态 QuadCubes 学习 μ(x,y,z,t)。训练时根据 CT 几何沿射线采样，积分得到预测投影，并与实测投影比较。动态 QuadCubes 将 `xyz`、`xyt`、`xzt` 和 `yzt` 分别送入多分辨率哈希编码，再拼接特征送入 MLP。

| 复现层次 | 验收标准 |
| --- | --- |
| 环境与 Demo | CUDA 扩展可导入，静态 Demo 生成切片，动态短跑生成 checkpoint 和可读 TIFF |
| 论文动态结果 | Fig. 3 导出 `T=0.8` 并与可获得的匹配真值比较。Fig. 4–5 按实测时间对齐盐水前缘及孔隙级事件 |
| 论文静态对照 | Fig. 2 在同一组 49 张锥束投影上比较 NeCT、FDK、OS-SART-TV 和 NAF |
| SMILE 迁移准备 | 记录需要替换的几何和正演接口，以及曝光积分与评估方案 |

## 2. 检查服务器资源

以下命令在已分配 GPU 的 Linux 计算节点上用 Bash 执行。若用 Slurm，从本集群申请一台节点上的两张 GPU，在该作业内执行。裸机长跑可先进入 `tmux new -s nect`，再在会话里执行。需要 Git、Conda、CUDA Toolkit 12.4、G++，以及对 GitHub、PyTorch wheel 源和 Zenodo 的访问。写入目录默认为 `~/research/nect`，可在克隆前更换。长任务需要作业时限覆盖实际训练时长。按代码块顺序执行，上一步出错时先按第 9 节排查。

```bash
nvidia-smi -L
nvidia-smi topo -m
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
command -v nvcc
nvcc --version
g++ --version
df -h .
free -h
```

- 查看拓扑中的 `NV#`，确认两卡之间是否安装 NVLink。论文报告验证过带 NVLink 的多卡运行。两卡独立跑任务只需要每个进程访问各自的 GPU。
- RTX A6000（Ampere）的计算能力为 `8.6`。如果服务器实际型号是 RTX 6000 Ada，则使用 `8.9`。 [NVIDIA 计算能力表](https://developer.nvidia.com/cuda/gpus)
- `nvidia-smi` 显示的是驱动支持的 CUDA 版本。扩展编译使用 `nvcc --version` 显示的 Toolkit，PyTorch 使用 `torch.version.cuda` 显示的构建版本。
- 预留投影解压、checkpoint 和导出空间。float32 体数据每时刻约占 `4 × Z × Y × X` 字节，另计文件开销。先按实际输出尺寸估算所需空间。

## 3. 获取 fork 并编译 CUDA 扩展

### 3.1 固定代码版本

服务器尚未有仓库时执行第一行。若 fork 需要登录，可使用已有权限的 SSH 地址 `git@github.com:Szymka/nect.git`。若已同步仓库，进入实际工作目录再核对远程地址与提交。

```bash
mkdir -p ~/research
test -d ~/research/nect/.git || git clone https://github.com/Szymka/nect.git ~/research/nect
cd ~/research/nect
git remote -v
git switch --detach 15d19832a33bbd817a12901d3f27865ef388fa5a
git rev-parse HEAD
git status --short
```

与上游发布版相比，当前提交在若干预设 YAML 中补了 `model` 字段，相关训练和导出代码一致。记录 fork 提交即可复用本文命令。服务器无法访问 GitHub 时，可先在本机打包并传输仓库，随后在服务器核对提交。

### 3.2 创建环境并安装

选用 Python 3.12、PyTorch 2.5.1 cu124、CUDA Toolkit 12.4、Lightning 2.5.2 和 tiny-cuda-nn v2.0。Python 3.11 也在仓库支持范围内。下面用 Conda 创建 Python 环境，CUDA 版 PyTorch 从官方 wheel 源安装。若服务器通过 `module` 管理 CUDA，先加载 12.4 对应模块，再按实际 Toolkit 路径设置 `CUDA_HOME`。 [NeCT 安装文档](https://haakonnese.github.io/nect/userguide/start/installation/) · [PyTorch 2.5.1 wheel](https://docs.pytorch.org/get-started/previous-versions/#v251) · [tiny-cuda-nn v2.0](https://github.com/NVlabs/tiny-cuda-nn/tree/v2.0)

```bash
conda create -n nect-repro python=3.12 pip -y
conda activate nect-repro

if [ -z "${CUDA_HOME:-}" ]; then
  export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
fi
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.6
export TCNN_CUDA_ARCHITECTURES=86
export MAX_JOBS=4
export MPLBACKEND=Agg
nvcc --version

python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
python -m pip install 'setuptools>=80,<81' wheel 'pybind11>=2.12' ninja requests PyYAML 'lightning==2.5.2'
python -m pip install --no-build-isolation \
  'git+https://github.com/NVlabs/tiny-cuda-nn.git@v2.0#subdirectory=bindings/torch'
python -m pip install --no-build-isolation -e .
```

仓库 [setup.py](../setup.py) 在构建期间要求 GPU 可见。使用 `--no-build-isolation` 可让 NeCT 和 tiny-cuda-nn 用当前环境的 CUDA 版 PyTorch 编译。若节点内存紧张，可将 `MAX_JOBS` 调低。

### 3.3 验收并保存环境记录

以下命令优先使用调度器提供的 GPU 标识。裸机默认选 `nvidia-smi` 列出的两张卡。共享裸机可先用 `export NECT_GPU_LIST=GPU-第一个UUID,GPU-第二个UUID` 指定获准使用的设备，UUID 从 `nvidia-smi -L` 复制。两个标识会写入 `repro-state/env.sh`。开启新终端或恢复会话后，重新激活 `nect-repro`，进入仓库并执行 `source repro-state/env.sh`。若换了调度作业，请在新分配内重新运行本节。

```bash
mkdir -p run-logs configs repro-state outputs
nect_gpu_list="${NECT_GPU_LIST:-${CUDA_VISIBLE_DEVICES:-}}"
if [ -z "$nect_gpu_list" ]; then
  nect_gpu_list="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -n 2 | paste -sd, -)"
fi
IFS=, read -r NECT_GPU0 NECT_GPU1 NECT_EXTRA_GPU <<< "$nect_gpu_list"
test -n "$NECT_GPU0" && test -n "$NECT_GPU1" && test -z "$NECT_EXTRA_GPU" &&
  test "$NECT_GPU0" != "$NECT_GPU1"
CUDA_VISIBLE_DEVICES="$NECT_GPU0,$NECT_GPU1" python - <<'PY'
import torch
import tinycudann
import nect
import nect.sampling.ct_sampling

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
print("NeCT checkout:", nect.__file__)
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
    assert torch.cuda.get_device_capability(i) == (8, 6)
    torch.ones(1, device=f"cuda:{i}").sum().item()
PY
printf 'export NECT_GPU0=%q NECT_GPU1=%q MPLBACKEND=Agg\n' "$NECT_GPU0" "$NECT_GPU1" > repro-state/env.sh
source repro-state/env.sh
python -m pip check
python -m pip freeze > run-logs/dependencies.txt
git rev-parse HEAD > run-logs/nect-commit.txt
nvidia-smi > run-logs/nvidia-smi.txt
nvidia-smi topo -m > run-logs/gpu-topology.txt
nvcc --version > run-logs/nvcc.txt
```

## 4. 跑通 Demo 并复现论文结果

先在仓库根目录创建本节共用的启动函数。它为每次训练生成独立目录，保存终端日志，以训练配置和最终 checkpoint 的 epoch 验证是否完成，并写下可直接用于导出的模型路径。失败时保留原运行目录，重新执行同一命令会创建新目录。正式运行期间可用 `tail -f run-logs/fig3.log` 等命令查看进度。

```bash
cat > repro-state/train.sh <<'BASH'
nect_train() (
  set -euo pipefail
  label="$1"
  config="$2"
  gpu="$3"
  if [ "$#" -eq 4 ]; then
    checkpoint="$(realpath "$4")"
    test -s "$checkpoint"
    run_dir="$(dirname "$(dirname "$(dirname "$checkpoint")")")"
    resume=(--ckpt "$checkpoint")
  else
    run_dir="$(mktemp -d "$PWD/outputs/${label}.XXXXXX")"
    resume=()
  fi
  printf 'Run directory: %s\n' "$run_dir" | tee "run-logs/${label}.log"
  export CUDA_VISIBLE_DEVICES="$gpu"
  { time python -u -m nect.reconstruct "$config" --log_path "$run_dir" --no-prune "${resume[@]}"; } \
    2>&1 | tee -a "run-logs/${label}.log"
  python - "$run_dir" "$label" <<'PY'
import sys
from pathlib import Path

import torch
import yaml

run_dir, label = Path(sys.argv[1]), sys.argv[2]
checkpoints = list(run_dir.rglob("model/checkpoints/last.ckpt"))
if len(checkpoints) != 1:
    raise SystemExit(f"Expected one checkpoint under {run_dir}, found {len(checkpoints)}")
checkpoint = checkpoints[0]
model_dir = checkpoint.parents[1]
config = yaml.safe_load((model_dir / "config.yaml").read_text())
state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
if state["epoch"] < config["epochs"]:
    raise SystemExit(f"Partial run: epoch {state['epoch']} of {config['epochs']}: {checkpoint}")
Path(f"repro-state/{label}.model").write_text(str(model_dir) + "\n")
print(f"Finished epoch {state['epoch']}: {model_dir}")
PY
)
BASH
printf 'source repro-state/train.sh\n' >> repro-state/env.sh
source repro-state/env.sh
```

重跑某个标签后，`repro-state/<标签>.model` 指向最近一次**通过校验**的运行。每次运行的目录由日志第一行给出。

### 4.1 运行静态 Demo

[Demo 00](../demo/00_static_reconstruct_from_file.py) 会获取作者的 `Carp-cone` 数据，用 49 张投影和 `quality="low"` 重建，输出 `carp.png`。作者的数据记录是 **Zenodo 16448474**，**Zenodo 16461048** 对应代码归档。启动多个训练进程前先完成数据下载。数据默认位于 `nect/data/`。 [动态投影与 Demo 数据](https://doi.org/10.5281/zenodo.16448474) · [论文代码归档](https://doi.org/10.5281/zenodo.16461048)

```bash
set -o pipefail
CUDA_VISIBLE_DEVICES="$NECT_GPU0" python -u demo/00_static_reconstruct_from_file.py \
  2>&1 | tee run-logs/carp-demo.log
test -s carp.png
```

### 4.2 生成动态短跑与论文参数配置

使用 `SimulatedFluidInvasion` 的 `geometry.yaml`、`projections.npy`，保持投影、角度和时间戳一一对应。本文用一轮短配置先验证训练和导出。[Demo 03](../demo/03_dynamic_reconstruction_video.py) 使用 `1x` 训练并导出视频，[Demo 04](../demo/04_dynamic_reconstruction_export_volume.py) 使用 `3x` 并导出体数据。复现 Fig. 3 时采用论文的 `4x`。本提交实际计算基础 epoch 数为 `ceil(49 × max(nDetector) / N)`，其中 `N` 是训练数据集投影数。 [训练循环](../nect/trainers/base_trainer.py)

```bash
python - <<'PY'
from pathlib import Path

import numpy as np
import yaml
from nect.config import get_cfg, get_dynamic_cfg
from nect.download_demo_data import download_demo_data

data = download_demo_data("SimulatedFluidInvasion").resolve()
geometry_path = data / "geometry.yaml"
projections_path = data / "projections.npy"
geometry = yaml.safe_load(geometry_path.read_text())
projections = np.load(projections_path, mmap_mode="r")
assert projections.ndim == 3
assert projections.shape[0] == len(geometry["angles"])
assert tuple(projections.shape[1:]) == tuple(geometry["nDetector"])
if geometry.get("timesteps") is not None:
    assert len(geometry["timesteps"]) == len(projections)
    assert np.all(np.diff(geometry["timesteps"]) >= 0)
print("Projection stack:", projections.shape, projections.dtype)
print("Voxel grid:", geometry["nVoxel"])

cfg = get_dynamic_cfg("quadcubes")
cfg.update(
    geometry=str(geometry_path), img_path=str(projections_path), epochs="4x",
    loss="L1", base_lr=0.0002, points_per_batch=5_000_000, plot_type="XZ",
)
cfg["warmup"].update(steps=5000, otype="linear")
cfg["lr_scheduler"].update(otype="cosine", lrf=0.01)
Path("configs/sim-fig3.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

cfg.update(
    epochs=1, points_per_batch=1_000_000, image_interval=-1, checkpoint_interval=-1
)
cfg["warmup"]["steps"] = 10
cfg["points_per_ray"].update(start=100, end=100, update_interval=1)
Path("configs/sim-smoke.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
for name in ("sim-fig3.yaml", "sim-smoke.yaml"):
    get_cfg(Path("configs") / name)
print("Possible ground-truth inputs:")
for asset in data.rglob("*"):
    if asset.is_file() and asset != projections_path and asset.suffix.lower() in {
        ".npy", ".npz", ".pkl", ".pickle", ".tif", ".tiff"
    }:
        print(asset)
PY
```

### 4.3 验证单卡和可选的双卡 DDP

先完成单卡短跑。需要验证两张卡共同训练同一模型时，再用相同配置运行双卡命令。NeCT 的 [训练器](../nect/trainers/base_trainer.py) 用 Lightning Fabric 自动选择可见 GPU。

```bash
nect_train smoke-1gpu configs/sim-smoke.yaml "$NECT_GPU0"
```

需要测 DDP 时，单独执行下面一行。

```bash
nect_train smoke-2gpu configs/sim-smoke.yaml "$NECT_GPU0,$NECT_GPU1"
```

- 检查 loss 为有限值、进程正常结束、各自生成 `model/checkpoints/last.ckpt`。双卡日志应显示两个 rank，运行中可用 `nvidia-smi` 查看两卡进程。
- DDP 在每张卡上保留模型副本，分配不同的投影并同步梯度。当前代码的实际学习率为 `base_lr × sqrt(points_per_batch × 可见卡数 / 1e6)`，每个 epoch 的优化步数也随卡数变化。单、双卡重建质量和耗时分别记录。 [配置实现](../nect/config.py)
- 当前 fork 的定时保存按 rank 各自的墙钟时间触发，`Fabric.save()` 有同步点。双卡短配置将 `checkpoint_interval` 设为 `-1`，仍会在训练结束时统一保存。长任务优先使用一任务一卡，以保留定时 checkpoint。 [训练器](../nect/trainers/base_trainer.py) · [Fabric 2.5.2 保存实现](https://lightning.ai/docs/fabric/2.5.2/_modules/lightning/fabric/fabric.html)

### 4.4 复现 Fig. 3 的模拟流体侵入

在一张卡上运行 `sim-fig3.yaml`。论文的动态设置为 QuadCubes、Adam、L1、基础学习率 `2e-4`、5000 步线性 warmup 和余弦调度，末端系数 `0.01`。配置以 `points_per_batch=5_000_000` 起跑，若单卡显存不足，降低该值后将实际配置记为变更。当前训练器还用该值的一半初始化采样器的点数预算。 [论文 Methods](https://doi.org/10.1038/s42005-025-02249-0) · [QuadCubes 配置](../nect/cfg/dynamic/quadcubes.yaml)

先创建下面的导出工具，再用短跑模型验证。工具自动读取上节保存的模型路径，按训练器的体素中心、空间填充和衰减恢复规则查询 INR。TIFF 按 `ZYX` 分层写盘，附带 XZ 中央截面，导出时检查有限值和全体尺寸。参数依次为运行标签、体素步长和归一化时刻。 [体素中心采样实现](../nect/trainers/base_trainer.py)

```bash
cat > repro-state/export_dynamic.py <<'PY'
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch

from nect import Geometry
from nect.config import get_cfg
from nect.data import NeCTDataset

label, stride_arg, *times = sys.argv[1:]
stride = int(stride_arg)
times = [float(t) for t in times]
assert stride >= 0 and times and all(0 <= t <= 1 for t in times)
base = Path(Path(f"repro-state/{label}.model").read_text().strip())
cfg = get_cfg(base / "config.yaml")
assert cfg.mode == "dynamic"
device = torch.device("cuda:0")
model = cfg.get_model().to(device).eval()
checkpoint = torch.load(base / "checkpoints/last.ckpt", map_location="cpu",
                        weights_only=True, mmap=True)
model.load_state_dict(checkpoint["model"])
del checkpoint
dataset = NeCTDataset(cfg, device="cpu")
geo = Geometry.from_cfg(cfg.geometry, reconstruction_mode=cfg.reconstruction_mode,
                        sample_outside=cfg.sample_outside)
minimum, maximum = dataset.minimum.item(), dataset.maximum.item()
del dataset
scale = (maximum - minimum) / geo.max_distance_traveled
assert np.isfinite(scale) and scale > 0

nz, ny, nx = cfg.geometry.nVoxel
pad = cfg.sample_outside
if stride == 0:
    # Query named voxel coordinates without exporting full volumes.
    with Path(f"repro-state/{label}-roi.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    coords = []
    for row in rows:
        z, y, x = (int(row[axis]) for axis in ("z", "y", "x"))
        assert 0 <= z < nz and 0 <= y < ny and 0 <= x < nx, row
        coords.append(((z + 0.5) / nz, (y + pad + 0.5) / (ny + 2 * pad),
                       (x + pad + 0.5) / (nx + 2 * pad)))
    grid = torch.tensor(coords, dtype=torch.float32, device=device)
    with torch.no_grad(), (base / "roi-attenuation.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["t_normalized", "roi", "mean_attenuation"])
        for t in times:
            values = (model(grid, t).float().flatten().cpu().numpy() * scale) + minimum
            assert np.isfinite(values).all()
            names = [row["roi"] for row in rows]
            for name in dict.fromkeys(names):
                writer.writerow([t, name, values[np.array(names) == name].mean()])
    print(base / "roi-attenuation.csv")
    raise SystemExit(0)

z_axis = (torch.arange(0, nz, stride, device=device) + 0.5) / nz
y_axis = (torch.arange(0, ny, stride, device=device) + pad + 0.5) / (ny + 2 * pad)
x_axis = (torch.arange(0, nx, stride, device=device) + pad + 0.5) / (nx + 2 * pad)
y, x = torch.meshgrid(y_axis, x_axis, indexing="ij")
yx = torch.stack((y.flatten(), x.flatten()), dim=1)
shape = (len(z_axis), len(y_axis), len(x_axis))
out = base / f"export_stride{stride}"
out.mkdir(exist_ok=True)

def planes(t):
    with torch.no_grad():
        for z in z_axis:
            grid = torch.cat((z.expand(len(yx), 1), yx), dim=1)
            values = torch.cat([model(tile, t).float() for tile in grid.split(131072)])
            plane = (values * scale + minimum).reshape(shape[1:]).cpu().numpy()
            if not np.isfinite(plane).all():
                raise ValueError(f"Non-finite attenuation at T={t}")
            yield plane

for t in times:
    stem = f"T{t:.6f}"
    path = out / f"{stem}.tiff"
    temporary = out / f"{stem}.partial.tiff"
    tifffile.imwrite(temporary, planes(t), shape=shape, dtype=np.float32, bigtiff=True,
                     photometric="minisblack", contiguous=True, metadata={"axes": "ZYX"})
    with tifffile.TiffFile(temporary) as tif:
        assert tif.series[0].shape == shape
    temporary.replace(path)
    volume = tifffile.memmap(path)
    plt.imsave(out / f"{stem}-xz.png", volume[:, len(y_axis) // 2, :], cmap="gray")
    print(path, shape)
PY

CUDA_VISIBLE_DEVICES="$NECT_GPU0" python repro-state/export_dynamic.py smoke-1gpu 4 0.8
```

短跑应得到 `export_stride4/T0.800000.tiff` 和同名截面 PNG。确认输出正常后进入下一节，正式的 Fig. 3 重建将在第一张卡上启动。

### 4.5 双卡并行复现 Fig. 3 与 Fig. 4–5

实验采集为 14 圈、1400 张投影。用作者发布的投影和几何保留原采集顺序、相邻圈旋转方向、时间戳与裁剪。以下脚本生成一份派生配置，按论文使用 `40x`，每射线采样点从 100 增到最长探测器边的 1.5 倍，在约 30% 的训练进度达到上限。 [论文 Methods](https://doi.org/10.1038/s42005-025-02249-0) · [Demo 07](../demo/07_reconstruct_from_cfg_file.py)

```bash
python - <<'PY'
from pathlib import Path

import yaml
from nect.config import get_cfg, get_dynamic_cfg
from nect.download_demo_data import download_demo_data

data = download_demo_data("Bentheimer").resolve()
released = yaml.safe_load((data / "config.yaml").read_text())
geometry_ref = released.get("geometry") or "SAME_FOLDER"
geometry_path = data / ("geometry.yaml" if geometry_ref == "SAME_FOLDER" else geometry_ref)
if not geometry_path.is_file() and (data / "geometry.yaml").is_file():
    geometry_path = data / "geometry.yaml"
geometry = yaml.safe_load(geometry_path.read_text())
projections = data / "projections"
assert projections.is_dir(), projections
suffixes = {".npy", ".raw", ".tiff", ".png", ".jpg", ".bmp"}
files = [p for p in projections.rglob("*") if p.is_file() and p.suffix.lower() in suffixes]
assert len(files) == len(geometry["angles"]) == 1400, (len(files), len(geometry["angles"]))
if geometry.get("timesteps") is not None:
    assert len(geometry["timesteps"]) == len(files)
    print("Time values in archive:", geometry["timesteps"][0], geometry["timesteps"][-1])
else:
    print("No per-projection timestamps in geometry.yaml; model uses uniform projection indices.")

cfg = get_dynamic_cfg("quadcubes")
sections = {k: cfg[k].copy() for k in ("optimizer", "warmup", "lr_scheduler", "points_per_ray")}
cfg.update(released)
for key, defaults in sections.items():
    cfg[key] = {**defaults, **(released.get(key) or {})}
cfg.update(
    model="quadcubes", mode="dynamic", geometry=str(geometry_path), img_path=str(projections),
    epochs="40x", loss="L1", base_lr=0.0002, lr=None, points_per_batch=5_000_000,
)
cfg["optimizer"]["otype"] = "Adam"
cfg["warmup"].update(steps=5000, otype="linear")
cfg["lr_scheduler"].update(otype="cosine", lrf=0.01)
cfg["points_per_ray"].update(start=100, end="1.5x", update_interval="0.3x", linear=True)
Path("configs/bentheimer-fig45.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
cfg.update(epochs=1, sparse_view=[0, 16], evaluation=None, points_per_batch=1_000_000,
           checkpoint_interval=-1, image_interval=-1)
cfg["warmup"]["steps"] = 10
cfg["points_per_ray"].update(start=100, end=100, update_interval=1)
Path("configs/bentheimer-smoke.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
for name in ("bentheimer-fig45.yaml", "bentheimer-smoke.yaml"):
    get_cfg(Path("configs") / name)
PY
```

先用 16 张投影验证 Bentheimer 的读盘、射线与保存，再启动长跑。这次读取会扫描原始投影以建立范围缓存。两张卡各跑一个进程，下面的两个后台任务可独立完成并生成各自结果。

```bash
nect_train bentheimer-smoke configs/bentheimer-smoke.yaml "$NECT_GPU1"

(
  nect_train fig3 configs/sim-fig3.yaml "$NECT_GPU0" &&
  CUDA_VISIBLE_DEVICES="$NECT_GPU0" python repro-state/export_dynamic.py fig3 1 0.8
) > run-logs/fig3-job.log 2>&1 &
fig3_pid=$!
(
  nect_train fig45 configs/bentheimer-fig45.yaml "$NECT_GPU1" &&
  CUDA_VISIBLE_DEVICES="$NECT_GPU1" python repro-state/export_dynamic.py fig45 4 0 0.5 1
) > run-logs/fig45-job.log 2>&1 &
fig45_pid=$!
printf 'Fig. 3 PID=%s, Fig. 4–5 PID=%s\n' "$fig3_pid" "$fig45_pid"
wait "$fig3_pid" || echo "Fig. 3 failed, see run-logs/fig3-job.log"
wait "$fig45_pid" || echo "Bentheimer failed, see run-logs/fig45-job.log"
```

正式运行产物可通过 `cat repro-state/fig3.model repro-state/fig45.model` 定位。Bentheimer 先生成归一化 `0 / 0.5 / 1` 三个低分辨率快照，可查看初、中、晚期动态。为近似 Fig. 4–5 的物理时间和定点曲线，继续使用下面的校准步骤。

**续跑中断的长任务。** 查看 `run-logs/fig45.log` 首行指定的运行目录，选中含优化器状态的 `model/checkpoints/last.ckpt`，通常每 900 秒生成一份。下面从最新日志定位它。将 `fig45` 和 GPU 标识替换为 `fig3` 和另一张卡即可续跑模拟任务。续跑沿用该次运行的输入配置和输出目录，记录续跑前后的日志。

```bash
failed_run="$(sed -n '1s/^Run directory: //p' run-logs/fig45.log)"
test -d "$failed_run" &&
ckpt="$(find "$failed_run" -path '*/model/checkpoints/last.ckpt' -print -quit)" &&
test -s "$ckpt" &&
cp run-logs/fig45.log "run-logs/fig45-before-resume-$(date +%s).log" &&
nect_train fig45 configs/bentheimer-fig45.yaml "$NECT_GPU1" "$ckpt" &&
CUDA_VISIBLE_DEVICES="$NECT_GPU1" python repro-state/export_dynamic.py fig45 4 0 0.5 1
```

**按投影时间换算。** 若有带论文时间零点的逐投影时间，在 `repro-state/bentheimer-seconds.txt` 中按几何文件顺序写入 1400 个秒值，每行一个，用论文时间零点统一计时。下面会将秒值映射到训练使用的归一化时间。相机时间或采集起点与 Fig. 4 的 `t=0` 有偏移时，先从原始记录确定并扣除偏移。只有投影序号时，先保留归一化时刻的快照。

```bash
python - <<'PY' > repro-state/bentheimer-target-times.txt &&
from pathlib import Path
import numpy as np
import yaml

cfg = yaml.safe_load(Path("configs/bentheimer-fig45.yaml").read_text())
geo = yaml.safe_load(Path(cfg["geometry"]).read_text())
seconds = np.loadtxt("repro-state/bentheimer-seconds.txt")
assert seconds.shape == (len(geo["angles"]),) and np.all(np.diff(seconds) > 0)
raw = geo.get("timesteps")
t = np.linspace(0, 1, len(seconds)) if raw is None else np.asarray(raw, dtype=float)
if t.max() > 1:
    t = t / t.max()
assert np.all(np.isfinite(t)) and np.all(np.diff(t) >= 0)
targets = np.array([0, 650, 700])
assert seconds[0] <= targets.min() and targets.max() <= seconds[-1]
print(" ".join(f"{value:.9f}" for value in np.interp(targets, seconds, t)))
PY
read -r t0 t650 t700 < repro-state/bentheimer-target-times.txt &&
CUDA_VISIBLE_DEVICES="$NECT_GPU1" python repro-state/export_dynamic.py fig45 1 "$t0" "$t650" "$t700"
```

**生成 Fig. 4 的衰减和差值检查图。** 以下命令从三个已校准的体数据取同一中央截面，可先检查盐水前缘是否合理。原图分割对照还需要作者的截面、ROI 和阈值。

```bash
python - <<'PY'
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import tifffile

base = Path(Path("repro-state/fig45.model").read_text().strip()) / "export_stride1"
times = np.loadtxt("repro-state/bentheimer-target-times.txt")
slices = []
for t in times:
    volume = tifffile.memmap(base / f"T{t:.6f}.tiff")
    slices.append(volume[:, volume.shape[1] // 2, :].copy())
deltas = [s - slices[0] for s in slices]
lo, hi = np.percentile(slices[0], [1, 99])
bound = max(float(np.percentile(np.abs(deltas[-1]), 99)), 1e-6)
fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
for i, seconds in enumerate([0, 650, 700]):
    axes[0, i].imshow(slices[i], cmap="gray", vmin=lo, vmax=hi)
    axes[0, i].set_title(f"{seconds} s")
    axes[1, i].imshow(deltas[i], cmap="coolwarm", vmin=-bound, vmax=bound)
    axes[1, i].set_title("Change from 0 s")
fig.savefig(base / "fig4-attenuation-check.png", dpi=180)
PY
```

**生成 Fig. 5 的 ROI 曲线。** 在 `repro-state/fig45-roi.csv` 填写表头 `roi,z,y,x` 及 ROI 内的原分辨率体素索引。同一 ROI 可以多行。下面用已校准的投影时刻，在两个事件窗口各产生一秒步长的查询时间，输出模型目录的 `roi-attenuation.csv`。模型在这些时刻的查询间隔与可分辨事件持续时间分别记录。

```bash
python - <<'PY' > repro-state/bentheimer-roi-times.txt &&
from pathlib import Path
import numpy as np
import yaml

cfg = yaml.safe_load(Path("configs/bentheimer-fig45.yaml").read_text())
geo = yaml.safe_load(Path(cfg["geometry"]).read_text())
seconds = np.loadtxt("repro-state/bentheimer-seconds.txt")
raw = geo.get("timesteps")
t = np.linspace(0, 1, len(seconds)) if raw is None else np.asarray(raw, dtype=float)
if t.max() > 1:
    t = t / t.max()
targets = np.r_[np.arange(558, 600), np.arange(2096, 2117)]
assert seconds[0] <= targets.min() and targets.max() <= seconds[-1]
normalized = np.interp(targets, seconds, t)
np.savetxt("repro-state/bentheimer-roi-time-map.csv", np.c_[targets, normalized],
           delimiter=",", header="seconds,t_normalized", comments="")
print(" ".join(f"{value:.12f}" for value in normalized))
PY
read -r -a roi_times < repro-state/bentheimer-roi-times.txt &&
CUDA_VISIBLE_DEVICES="$NECT_GPU1" python repro-state/export_dynamic.py fig45 0 "${roi_times[@]}"
```

用 `bentheimer-roi-time-map.csv` 将曲线时间换回秒。检查孔隙 ROI 在 `2105 s` 附近的上升、盐粒 ROI 在 `573 s` 附近的下降，再按论文中的误差函数拟合。缺作者 ROI 时，可对本次体数据自选区域出曲线，并注明位置。补充材料中的单次与周期性开关幻体应按 Supplementary Note 5.3 的对应幻体及采样方案开展。

**核验 Fig. 3 模拟重建。** 本次后台运行将在运行目录根层生成 `T0.800000.tiff`、`T0.800000-XZ-comparison.png` 和 `result.json`，并使用同目录下已对齐的 `sim-gt-t08.npy`。使用上面的手动导出工具时，结果位于模型目录的 `export_stride1/`。将匹配真值保存为 `repro-state/sim-gt-t08.npy` 后，可用以下命令生成中央截面与误差对照。取得 Fig. 3 的原始切片与 ROI 时，用原位置替换中间切片索引。

```bash
python - <<'PY'
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import tifffile

gt_path = Path("repro-state/sim-gt-t08.npy")
if not gt_path.is_file():
    raise SystemExit("缺少匹配真值 repro-state/sim-gt-t08.npy")
out = Path(Path("repro-state/fig3.model").read_text().strip()) / "export_stride1"
gt = np.load(gt_path, mmap_mode="r")
pred = tifffile.memmap(out / "T0.800000.tiff")
assert gt.ndim == 3 and gt.shape == pred.shape
idx = gt.shape[1] // 2
a, b = gt[:, idx, :].astype(np.float32), pred[:, idx, :]
assert np.isfinite(a).all()
lo, hi = float(a.min()), float(a.max())
err = b - a
bound = max(float(np.abs(err).max()), 1e-6)
fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
for ax, image, title in zip(axes[:2], (a, b), ("Ground truth", "NeCT")):
    ax.imshow(image, cmap="gray", vmin=lo, vmax=hi)
    ax.set_title(title)
axes[2].imshow(err, cmap="coolwarm", vmin=-bound, vmax=bound)
axes[2].set_title("NeCT - ground truth")
fig.savefig(out / "fig3-comparison.png", dpi=180)
print("Central XZ MAE:", float(np.abs(err).mean()))
PY
```

### 4.6 复现 Fig. 2 的静态定量对照

这一流程生成 Stag Beetle 的一组 49 视角锥束投影、静态 NeCT、FDK 和 OS-SART-TV 体数据，以及 PSNR/SSIM 和同尺度切片。选用 TIGRE v3.3.1 源码构建，以复用前面验证过的 Toolkit。比较使用 fork 自带的 SciVis 几何生成器，OS-SART-TV 用下文显式记录的参数。精确核对论文 Fig. 2 的数值还需匹配 Supplementary Note 4 中每个数据集的预处理、几何、算法设置和 SSIM 定义。 [TIGRE 安装](https://cern.github.io/TIGRE/install/python.html) · [静态数据加载与投影](../nect/scivis_data.py)

```bash
TIGRE_CUDA_ARCH=86 python -m pip install 'git+https://github.com/CERN/TIGRE.git@v3.3.1'
python -m pip install scikit-image
python -c 'from tigre.algorithms import fdk, ossart_tv'
python -m pip freeze > run-logs/dependencies-fig2.txt

export PROJECTION_BASE_PATH="$PWD/nect/data/scivis"
gt_dir="$PROJECTION_BASE_PATH/Static/Stagbeetle/GT"
raw=stag_beetle_832x832x494_uint16.raw
mkdir -p "$gt_dir"
if [ ! -f "$gt_dir/$raw" ]; then
  curl --fail --location --retry 3 --continue-at - \
    --output "$gt_dir/$raw.part" \
    "https://klacansky.com/open-scivis-datasets/stag_beetle/$raw" &&
  mv "$gt_dir/$raw.part" "$gt_dir/$raw"
fi
test "$(stat -c %s "$gt_dir/$raw")" -eq "$((832 * 832 * 494 * 2))"
sha256sum "$gt_dir/$raw" | tee run-logs/stagbeetle.sha256
cat > "$gt_dir/config.yaml" <<'YAML'
file_name: stag_beetle_832x832x494_uint16.raw
dtype: '<u2'
size: [494, 832, 832]
flip_z: false
YAML
```

下载失败时，从 [Open SciVis 的 Stag Beetle 条目](https://klacansky.com/open-scivis-datasets/) 在可联网机器获取同名 RAW，上传至 `$PROJECTION_BASE_PATH/Static/Stagbeetle/GT/`，然后重新验证字节数。这里的 YAML 使用 `[Z,Y,X]` 尺寸及加载器的默认翻转，评估使用同一次加载得到的真值方向。

```bash
export PROJECTION_BASE_PATH="$PWD/nect/data/scivis"
CUDA_VISIBLE_DEVICES="$NECT_GPU0" python - <<'PY'
from pathlib import Path

import numpy as np
import yaml
from nect.config import get_cfg, get_static_cfg
from nect.scivis_data import SciVisDataset

data = SciVisDataset(dataset="Stagbeetle")
data.generate_projections(method="tigre", nangles=49, save=True)
folder = (data.base_path / data.dataset_name / "sinogram_nangles_49_interpolated").resolve()
np.save(folder / "ground-truth.npy", data.get_scaled_gt())
cfg = get_static_cfg("hash_grid")
cfg.update(
    geometry=str(folder / "geometry.yaml"), img_path=str(folder / "sinogram_nangles_49.npy"),
    epochs="4x", loss="L1", base_lr=0.001, points_per_batch=5_000_000, save_volume=True,
    checkpoint_interval=-1,
)
cfg["encoder"].update(n_levels=23, n_features_per_level=4, log2_hashmap_size=23, base_resolution=16)
cfg["net"].update(n_neurons=128, n_hidden_layers=4)
cfg["warmup"].update(steps=5000, otype="linear")
cfg["lr_scheduler"].update(otype="cosine", lrf=0.01)
Path("configs/stagbeetle-fig2.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
get_cfg(Path("configs/stagbeetle-fig2.yaml"))
PY

nect_train fig2 configs/stagbeetle-fig2.yaml "$NECT_GPU0"
CUDA_VISIBLE_DEVICES="$NECT_GPU0" python - <<'PY'
from pathlib import Path
import numpy as np
from tigre.algorithms import fdk, ossart_tv
from nect.config import get_cfg
from nect.fdk import tigre_geometry_from_geometry

cfg = get_cfg(Path("configs/stagbeetle-fig2.yaml"))
geo = tigre_geometry_from_geometry(cfg.geometry)
projs = np.ascontiguousarray(np.load(cfg.img_path), dtype=np.float32)
angles = np.asarray(cfg.geometry.angles, dtype=np.float32)
if not cfg.geometry.radians:
    angles = np.deg2rad(angles)
assert projs.shape == (49, *cfg.geometry.nDetector) and angles.size == 49
out = Path(Path("repro-state/fig2.model").read_text().strip()).parent / "comparison"
out.mkdir(exist_ok=True)
np.save(out / "fdk.npy", fdk(projs, geo, angles))
np.save(out / "ossart-tv.npy", ossart_tv(
    projs, geo, angles, 20, blocksize=10, tviter=50, tvlambda=50,
))
print(out)
PY
```

下面按同一强度范围 `[0,1]` 评估三种重建。NeCT 原始 `images/final.npy` 按公开 API 的旋转恢复到 SciVis 真值方向，FDK 和 OS-SART-TV 已在 TIGRE 几何中输出。脚本计算全体 PSNR 和逐轴向切片平均 SSIM，使用 CPU 避免 A6000 触发仓库内置 SSIM 显存门槛。论文 Stag Beetle 的 NeCT 参考值为 **45.6 dB / 0.996**。 [论文 Fig. 2](https://doi.org/10.1038/s42005-025-02249-0) · [静态评估器](../nect/trainers/scivis_trainer.py) · [TIGRE API](https://cern.github.io/TIGRE/api/python/algorithms.html)

```bash
python - <<'PY'
import csv
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import yaml
from skimage.metrics import structural_similarity

run = Path(Path("repro-state/fig2.model").read_text().strip()).parent
out = run / "comparison"
cfg = yaml.safe_load(Path("configs/stagbeetle-fig2.yaml").read_text())
gt = np.load(Path(cfg["img_path"]).with_name("ground-truth.npy"), mmap_mode="r")
methods = {
    "NeCT": np.rot90(np.load(run / "images/final.npy", mmap_mode="r"), 2, (1, 2)),
    "FDK": np.load(out / "fdk.npy", mmap_mode="r"),
    "OS-SART-TV": np.load(out / "ossart-tv.npy", mmap_mode="r"),
}
if (out / "naf-aligned.npy").is_file():
    methods["NAF"] = np.load(out / "naf-aligned.npy", mmap_mode="r")
mid = gt.shape[0] // 2
fig, axes = plt.subplots(1, len(methods) + 1, figsize=(14, 4), constrained_layout=True)
axes[0].imshow(gt[mid], cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Ground truth")
with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["method", "volume_psnr_db", "mean_axial_ssim"])
    for ax, (name, reconstruction) in zip(axes[1:], methods.items()):
        assert reconstruction.shape == gt.shape
        squared_error = 0.0
        ssim_sum = 0.0
        for actual, estimate in zip(gt, reconstruction):
            assert np.isfinite(actual).all() and np.isfinite(estimate).all()
            squared_error += float(np.square(estimate - actual, dtype=np.float64).sum())
            ssim_sum += structural_similarity(actual, estimate, data_range=1.0)
        psnr = math.inf if squared_error == 0 else -10 * math.log10(squared_error / gt.size)
        writer.writerow([name, psnr, ssim_sum / gt.shape[0]])
        ax.imshow(reconstruction[mid], cmap="gray", vmin=0, vmax=1)
        ax.set_title(name)
fig.savefig(out / "fig2-slices.png", dpi=180)
print((out / "metrics.csv").read_text())
PY
```

这一步会生成 `comparison/metrics.csv` 和 `comparison/fig2-slices.png`。完整四算法对照还需把 [NAF 官方实现](https://github.com/ruyi-zha/naf_cbct) 或作者的 NAF 配置接到本节同一批投影和几何，保持探测器坐标、角度及衰减强度一致。拿到同一体素网格的结果后保存为同目录的 `naf-aligned.npy`，重跑评估块即可纳入。当前 fork 未附这一适配及逐数据集的精确 Fig. 2 配置。

## 5. 测量耗时、显存与导出开销

在服务器另一个终端定期记录两卡占用。在固定步数的早期和较高采样密度的后期各测一段，用稳定步时估算训练时间，再加上数据加载、保存和导出开销。论文的**物理时间分辨率**和服务器的**训练墙钟时间**分别报告。

```bash
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 2 \
  | tee run-logs/gpu-samples.csv
```

每次实验记录 GPU 与拓扑、源码提交和依赖、数据版本与校验和、投影数量和探测器尺寸、配置和日志、实际步数、峰值显存、训练及导出用时、输出尺寸与时间点。质量比较时保留 loss、带匹配 GT 的指标和可用的留出投影误差。训练器内部的某些读数固定取 NVML 枚举的第 0 张卡，两卡显存以服务器逐卡采样和对应进程日志核对。 [NVML 查询位置](../nect/config.py) · [训练日志实现](../nect/trainers/base_trainer.py)

## 6. 代码阅读顺序与复现记录

沿一次训练调用从数据加载跟到 loss 与导出。

| 模块 | 代码入口 | SMILE 迁移时的关注点 |
| --- | --- | --- |
| 数据加载 | [data.py](../nect/data.py) | SXI 维度、计数或亮度单位、曝光窗元数据 |
| 几何定义 | [geometry.py](../nect/sampling/geometry.py) | 卫星位置、姿态、光轴、像素方向与时间变化几何 |
| 射线采样 | [projector.py](../nect/sampling/projector.py)、[ct_sampling.cu](../nect/sampling/ct_sampling.cu) | 真实视线与磁层坐标系变换 |
| INR 编码 | [networks.py](../nect/network/networks.py) | QuadCubes 编码、坐标归一化和动态结构 |
| 投影积分与损失 | [base_trainer.py](../nect/trainers/base_trainer.py)、[config.py](../nect/config.py) | SWCX 发射率视线积分、曝光积分、光子计数噪声及背景 |
| 导出与评估 | [dynamic_export.py](../nect/dynamic_export.py)、[evaluator.py](../nect/src/evaluation/evaluator.py) | 导出分钟级发射率场并计算体域指标 |

## 7. 从 NeCT 迁移到 SMILE 的实施步骤

NeCT 用 CT 投影反演衰减系数。SMILE SXI 面向光学薄 SWCX 软 X 射线发射成像，网络输出应对应体发射率，正演需使用仪器几何和曝光积分。

### 7.1 准备可控的合成数据

- 选取具有分钟级时间序列的三维发射率真值场，明确坐标系、范围、网格间距和时间戳。
- 用轨道与姿态数据生成各观测时刻的视线几何，保存卫星位置、姿态、探测器像素方向和坐标变换。
- 生成无噪声瞬时投影和 300 秒曝光积分图像，逐步加入光子计数噪声、背景和仪器响应。
- 保留真值场、瞬时投影、曝光积分投影和观测几何，供独立验证。

### 7.2 替换物理正演算子

光学薄观测的简化曝光平均模型为

$$
I_{p,k} \approx \frac{1}{\Delta t}\int_{t_k}^{t_k+\Delta t}
\int_{\mathrm{LOS}_p(t)} \varepsilon(\mathbf r,t)\,\mathrm ds\,\mathrm dt.
$$

其中 $\varepsilon$ 是体发射率，$\Delta t$ 是曝光时长。以光子计数作为观测时，再建模有效面积、能量响应、曝光时间、背景和泊松计数过程，积分和计数单位按 SXI 数据产品定义核对。

### 7.3 在曝光窗内联合查询时空场

- 给每幅 SXI 图像记录曝光起止时间。在曝光窗内选择时间积分节点，沿每个时刻的真实视线积分，然后做时间积分。
- 若卫星姿态或位置在曝光内变化，在各节点重新计算射线几何。先以固定几何验证正演，再加入轨道与姿态变化。

### 7.4 评估时间超分辨率

| 评价层面 | 指标 |
| --- | --- |
| 投影域一致性 | 留出投影 MAE、RMSE，计数数据使用 Poisson NLL 或 deviance |
| 三维场精度 | 体域 MAE、RMSE、相对误差及分区域统计 |
| 动态变化 | 每分钟误差、变化幅度误差、事件时刻偏差 |
| 结构保持 | 磁层顶和弓激波等边界位置偏差 |
| 可恢复性 | 不同噪声、视角覆盖和太阳风条件下相对真值的表现 |

对比静态重建、逐时刻重建、时间插值与联合时空 INR。固定输入观测、曝光模型和测试真值，量化连续时空建模对分钟级动态恢复的贡献。

## 8. 建议的五个工作日排期

| 时间 | 任务 | 当日交付物 |
| --- | --- | --- |
| 第 1 天 | 检查双卡与工具链，编译 CUDA 扩展 | 版本、拓扑与导入记录 |
| 第 2 天 | 跑静态 Demo、单卡动态短跑和可选双卡短跑 | 静态切片、动态 checkpoint、显存和耗时记录 |
| 第 3 天 | 分配两张卡分别开始 Fig. 3 与 Fig. 4–5 长跑 | 配置、运行日志、首个 checkpoint |
| 第 4 天 | 导出可用的指定时刻体数据，准备静态对照 | TIFF、图表对照及代码模块清单 |
| 第 5 天 | 汇总已完成结果和后续实验，梳理 SMILE 接口 | 复现记录、SMILE 正演与数据接口方案 |

以上用于安排工作。Fig. 2 全数据集对照及 Bentheimer `40x` 的完成时间按服务器实测滚动更新。

## 9. 常见问题排查

| 现象 | 优先检查与处理 |
| --- | --- |
| PyTorch 看不到 GPU | 检查作业分配、容器 GPU 映射、驱动和 PyTorch 的 CUDA 构建，确认后再编译 |
| CUDA 扩展编译失败 | 核对 `CUDA_HOME`、`nvcc`、主机编译器、架构 `86`、`python -m pip` 对应环境。构建内存不足时调低 `MAX_JOBS` |
| 导入 `cv2` 报缺少 `libGL.so.1` | Ubuntu/Debian 可由管理员装 `libgl1`，或在当前 Conda 环境用 `conda install -c conda-forge libgl` 后重试导入 |
| 动态数据下载失败 | 检查计算节点访问 Zenodo、写权限与剩余空间。也可在可联网机器下载对应 ZIP，按 Zenodo 校验和验证并解压至 `nect/data/<数据集名>/` |
| GPU 显存不足 | 先降低 `points_per_batch` 并记录实际值。采用 `auto` 时注意当前代码使用物理 GPU 0 的 NVML 读数估算 |
| 双卡训练卡住 | 确认两张卡同属一个节点且两个 rank 均启动，观察拓扑和 NCCL 日志，核对短跑已关闭定时保存 |
| 找不到 checkpoint 或导出失败 | 确认训练正常结束，导出传入含配置及 `checkpoints/last.ckpt` 的 `model` 目录。保留配置引用的投影文件，先导出少量时刻 |
| 重建错位、模糊或损失异常 | 检查数组布局、投影文件排序、角度单位、几何、时间戳和归一化，先用官方数据复核 |

**离线导入作者数据。** 在可访问 [Zenodo](https://doi.org/10.5281/zenodo.16448474) 的机器下载 `Carp-cone.zip`、`SimulatedFluidInvasion.zip` 和 `Bentheimer.zip`，用 Zenodo 显示的校验和核对文件后传到服务器的 `~/nect-archives/`。对于下载中断留下的同名数据目录，先核查内容。保留残留目录以便排查，再用下面的命令从完整 ZIP 放入缺失数据集。退出后重跑对应的小节。

```bash
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile

cache = Path("nect/data").resolve()
cache.mkdir(parents=True, exist_ok=True)
for name in ("Carp-cone", "SimulatedFluidInvasion", "Bentheimer"):
    dst = cache / name
    if dst.exists():
        print(f"Already present, validate with the corresponding step: {dst}")
        continue
    archive = Path.home() / "nect-archives" / f"{name}.zip"
    with ZipFile(archive) as z:
        damaged = z.testzip()
        if damaged is not None:
            raise ValueError(f"Corrupt archive member: {damaged}")
        roots = {Path(item.filename).parts[0] for item in z.infolist() if item.filename}
        z.extractall(cache if roots == {name} else dst)
    print(dst)
PY
```

## 10. 复现完成验收清单

- [x] 记录两张 A6000 的型号、驱动、CUDA、拓扑、PyTorch 和 Python 版本。
- [x] 核对实际运行的 fork 提交，验证两个 CUDA 扩展均能导入。
- [x] 静态 Demo 写出可读切片，单卡动态短跑写出 checkpoint，指定时刻 TIFF 已用 `tifffile` 读回验证。
- [x] 校验 `SimulatedFluidInvasion` 的投影数据和几何，并从作者发布的匹配 phantom 提取 Fig. 3 的 `T=0.8` 真值。
- [ ] Fig. 3 保留 `T=0.8` 的重建体和切片，对应真值可用时生成差值图。
- [ ] Fig. 4–5 保留真实时间与模型时刻的对照，以及切片、ROI 和选定的衰减曲线。
- [ ] Fig. 2 保留相同输入下各方法的 PSNR/SSIM、评估配置与参考值。
- [ ] 归档训练配置、checkpoint、日志、耗时、峰值显存和输出路径。
- [ ] 记录 NeCT 与 SMILE 的几何和曝光积分接口差异。

## 11. 官方资料与引用

- [论文与补充材料](https://doi.org/10.1038/s42005-025-02249-0)
- [论文数据集（Zenodo 16448474）](https://doi.org/10.5281/zenodo.16448474)
- [论文代码归档（Zenodo 16461048）](https://doi.org/10.5281/zenodo.16461048)
- [上游 NeCT](https://github.com/haakonnese/nect) · [NeCT 用户文档](https://haakonnese.github.io/nect/) · [执行所用 fork](https://github.com/Szymka/nect)

## 12. 归档结果与缺件

- 从 `repro-state/*.model` 找到各次训练目录。保留 `configs/`、`run-logs/`、最终 checkpoint、导出的 TIFF/PNG、曲线和 `metrics.csv`。日志中附训练是否完成、实测时长和显存。
- 对照 Fig. 3 的匹配真值、Fig. 4–5 的时间和 ROI、Fig. 2 的 NAF 与正式基线配置，记录哪些已取得，哪些只能生成定性或独立对照。
- 配置生成、checkpoint 核验和后处理已用样例检查。真实数据包、GPU 编译与正式重建以目标服务器产物为准。
