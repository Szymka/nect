# NeCT 容器运行环境

服务端 SSH 别名为 `radiation-ssh-container`，项目位于 `/workspace/smile/code/nect`。项目使用独立的 Python 虚拟环境 `/workspace/smile/.venvs/nect-repro`，由容器已有的 `/opt/conda/bin/python` 创建。

| 组件 | 复现配置 |
| --- | --- |
| Python | 3.11.12，符合 NeCT 支持的 3.11–3.12 |
| PyTorch / torchvision | 2.7.0+cu128 / 0.22.0+cu128 |
| CUDA Toolkit | 12.8.61，`/usr/local/cuda-12.8` |
| Lightning | 2.5.2 |
| tiny-cuda-nn | v2.0，带固定提交的子模块源码 |
| GPU 编译目标 | RTX A6000，计算能力 8.6 |

容器的 DNS 解析会超时，cu124 wheel 从联网机器下载也多次超时。本容器采用仓库[安装说明](userguide/start/installation.md)支持的 PyTorch 2.7 和 CUDA 12.x 组合，PyTorch 及其 CUDA 运行库从容器基础环境复制到独立环境。`f290912` 与[复现步骤](NeCT_A6000复现实施步骤文档.md)指定的 `15d1983` 之间只有复现文档变更，训练和导出源码一致。

## 激活和验收

登录容器后执行以下命令。重新登录后再次激活。

```bash
cd /workspace/smile/code/nect
source /workspace/smile/.venvs/nect-repro/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH:/opt/conda/bin"
export TORCH_CUDA_ARCH_LIST=8.6 TCNN_CUDA_ARCHITECTURES=86 MAX_JOBS=2
export MPLBACKEND=Agg

python --version
nvcc --version
python -m pip check
python - <<'PY'
import lightning
import torch
import torchvision
import tinycudann
import nect
import nect.sampling.ct_sampling

assert torch.__version__ == "2.7.0+cu128" and torch.version.cuda == "12.8"
assert torchvision.__version__ == "0.22.0+cu128"
assert lightning.__version__ == "2.5.2"
assert torch.cuda.is_available()
assert torch.cuda.get_device_capability(0) == (8, 6)
print(nect.__file__, torch.cuda.get_device_name(0))
PY
```

## 重建环境

```bash
/opt/conda/bin/python -m venv /workspace/smile/.venvs/nect-repro
```

按上节加载变量。容器可联网时，在容器内安装 PyTorch、基本构建依赖和 [tiny-cuda-nn v2.0](https://github.com/NVlabs/tiny-cuda-nn/tree/v2.0)。[PyTorch 历史版本](https://docs.pytorch.org/get-started/previous-versions/#v270)

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.4 opencv-python==4.11.0.86 \
  lightning==2.5.2 pytorch-lightning==2.5.2 setuptools==80.9.0 \
  pybind11==2.13.6 pynvml==13.0.1 wheel ninja requests PyYAML
python -m pip install --no-build-isolation \
  'git+https://github.com/NVlabs/tiny-cuda-nn.git@v2.0#subdirectory=bindings/torch'
python -m pip install --no-build-isolation -e /workspace/smile/code/nect
python -m pip check
```

容器无法解析官方源时，先复用已安装的相同版本包，再从联网机器转存其余 Linux x86-64 / CPython 3.11 wheel、tiny-cuda-nn 源码及固定提交的子模块。本容器的离线文件保存在 `/workspace/smile/.nect-repro-bundle`。以下命令依赖容器现有的 `/opt/conda` 基础环境，安装前应确认其 PyTorch 和 CUDA 版本与上表一致。

```bash
bundle=/workspace/smile/.nect-repro-bundle
/opt/conda/bin/python -I "$bundle/seed_runtime.py" "$VIRTUAL_ENV/bin/python"
python -m pip install --no-index --no-deps "$bundle"/wheels/*.whl

# 构建前让已分配的 A6000 对进程可见。
export LIBRARY_PATH="$CUDA_HOME/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
python -m pip install --no-index --no-build-isolation --no-deps "$bundle/tiny-cuda-nn/bindings/torch"
python -m pip install --no-index --no-build-isolation --no-deps -e /workspace/smile/code/nect
python -m pip check
```

## 首次复现

运行 [Carp 静态 Demo](../demo/00_static_reconstruct_from_file.py)。脚本使用作者的 49 张投影，在线时会自动下载数据。离线时先按 [Zenodo 数据记录](https://zenodo.org/records/16448474)校验 `Carp-cone.zip`，将其中的 `projections.npy` 放到 `/workspace/smile/code/nect/nect/data/Carp-cone/`。

从作业分配或 `nvidia-smi -L` 选择获准使用且显存充足的一张 A6000，将其标识填入 `CUDA_VISIBLE_DEVICES`。以下命令在独立目录保留日志和截面。PNG 可读且命令成功退出后完成首步验证。

```bash
set -o pipefail
export CUDA_VISIBLE_DEVICES='<获准使用的 GPU UUID 或编号>'
mkdir -p /workspace/smile/.nect-repro-runs
run_dir=$(mktemp -d /workspace/smile/.nect-repro-runs/carp.XXXXXX)
cd "$run_dir"
python -u /workspace/smile/code/nect/demo/00_static_reconstruct_from_file.py 2>&1 | tee carp-demo.log
python - <<'PY'
from PIL import Image

with Image.open("carp.png") as image:
    image.verify()
PY
```

NeCT 的自动批量大小读取物理 GPU 0 的空闲显存。GPU 0 忙时，在显存充足的已分配 GPU 上使用固定批量。用下方命令替换上面的 `python -u … | tee …` 命令，仍执行原 Demo、原投影和 `quality="low"`。

```bash
python -u - <<'PY' 2>&1 | tee carp-demo.log
from functools import partial
import runpy

import nect

nect.reconstruct = partial(nect.reconstruct, config_override={"points_per_batch": 1_000_000})
runpy.run_path("/workspace/smile/code/nect/demo/00_static_reconstruct_from_file.py", run_name="__main__")
PY
```
