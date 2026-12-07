# 从零部署 ComfyUI MiniMax H3 图生视频和文生视频

在一张 Ascend 910B3 上部署 ComfyUI v0.47.0，用样例工作流生成图生视频（I2V）和文生视频（T2V）。两份样例均为 **1344×768、124 帧、24 fps、Turbo 8 步**，输出带双声道音轨的 MP4。

## 环境与目录

实测底座为 `quay.nju.edu.cn/ascend/vllm-omni:v0.30.0`。已有其他昇腾容器时，可以复用能访问 NPU 和匹配驱动、具备 CANN 9.1.0 与 910B 算子包的 AArch64 Linux 环境。实测 Python 为 3.12.13，配套版本是 PyTorch `2.10.0+cpu`、torch-npu `2.10.0.post4` 和 torchvision `0.25.0+cpu`。vLLM 相关组件可从部署清单中省去。 [Ascend 版本配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

```text
/workspace/
├── ComfyUI/                     # v0.47.0 源码
└── minimax-h3/
    ├── .venv/
    ├── start.sh
    ├── ascend-rmsnorm.patch
    ├── input/
    │   └── wallhaven-gjwg7l.jpg   # I2V 样例首帧
    ├── workflows/
    │   ├── minimax_h3_i2v.json
    │   └── minimax-h3-t2v.json
    ├── models/                  # 软链接，子目录与模型盘对应
    │   ├── diffusion_models/
    │   ├── text_encoders/
    │   ├── vae/
    │   └── loras/
    └── output/video/            # 生成的 MP4

/data/MiniMax-H3/                 # 权重原文件，约 49.8 GiB
├── diffusion_models/
├── text_encoders/
├── vae/
└── loras/
```

从空工作区开始时，按目录树放好随文提供的文件。 启动脚本 (start.sh) · RMSNorm 补丁 (ascend-rmsnorm.patch) · I2V 工作流 (minimax_h3_i2v.json) · T2V 工作流 (minimax-h3-t2v.json) · 样例首帧 (wallhaven-gjwg7l.jpg)


## 1. 安装 ComfyUI

在 Bash 中执行。已有同版本源码时可跳过克隆。虚拟环境通过 `--system-site-packages` 复用容器已有的 Python 包。

```bash
export H3_APP=/workspace/minimax-h3
export H3_COMFY=/workspace/ComfyUI
export H3_MODELS=/data/MiniMax-H3

mkdir -p "$H3_APP"/{input,workflows,output}
mkdir -p "$H3_APP/models"/{diffusion_models,text_encoders,vae,loras}
mkdir -p "$H3_MODELS/loras"

git clone --depth 1 --branch v0.47.0 https://github.com/Comfy-Org/ComfyUI.git "$H3_COMFY"
python -m venv --system-site-packages "$H3_APP/.venv"
source "$H3_APP/.venv/bin/activate"
```

容器缺少配套的 PyTorch、torchvision 或 torch-npu 时，先在虚拟环境内执行下面两条命令。

```bash
python -m pip --isolated install --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.10.0+cpu' 'torchvision==0.25.0+cpu'
python -m pip --isolated install --index-url https://pypi.org/simple 'torch-npu==2.10.0.post4'
```

安装项目依赖，并应用 RMSNorm 兼容补丁。已有补丁的源码可跳过 `git apply`。

```bash
python -m pip --isolated install --index-url https://pypi.org/simple \
  -r "$H3_COMFY/requirements.txt" 'huggingface_hub==1.32.0'
git -C "$H3_COMFY" apply "$H3_APP/ascend-rmsnorm.patch"
```

## 2. 下载权重并链接

两份样例共用以下五份权重。已有的权重和正确的软链接可跳过对应操作。

```bash
export HF_ENDPOINT="https://hf-mirror.com"

h3_weights=(
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
  vae/minimax_h3_video_vae_int8_convrot.safetensors
  vae/minimax_h3_audio_vae_fp32.safetensors
)
h3_lora=minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors

hf download Comfy-Org/MiniMax-H3 "${h3_weights[@]}" --local-dir "$H3_MODELS"
hf download lightx2v/Minimax-h3-Turbo "$h3_lora" --local-dir "$H3_MODELS/loras"

for model in "${h3_weights[@]}" "loras/$h3_lora"; do
  ln -sT -- "$H3_MODELS/$model" "$H3_APP/models/$model"
done
```

## 3. 启动并运行样例

把 `0` 改为实际可用的物理 NPU 编号，然后启动服务。CANN 如果安装在其他位置，将 `start.sh` 中的 `set_env.sh` 改为实际路径。

```bash
cd "$H3_APP"
ASCEND_RT_VISIBLE_DEVICES=0 bash start.sh
```

浏览器打开 `http://127.0.0.1:8188`。远程使用时，先在本机执行 `ssh -N -L 8188:127.0.0.1:8188 用户名@服务器地址`，再打开同一地址。

| 工作流 | 在网页中的操作 |
| --- | --- |
| T2V | 打开 T2V 工作流 (workflows/minimax-h3-t2v.json)，使用样例提示词或替换为自己的提示词。 |
| I2V | 打开 I2V 工作流 (workflows/minimax_h3_i2v.json)，在 **Load Image** 选择 样例首帧 (wallhaven-gjwg7l.jpg) 或上传自己的图片，再填写提示词。 |

保留工作流预设的 INT8 视频 VAE 和 Turbo 8 步，点击 **运行（Queue）**。在 **Save Video** 预览成片，文件位于 `$H3_APP/output/video/`。

## 样例成片

### I2V 图生视频

![MiniMax H3 图生视频样例](i2v.gif)

### T2V 文生视频

![MiniMax H3 文生视频样例](t2v.gif)

## 当前配置实测

每种工作流运行两次，使用不同提示词并保持种子一致。下表取两轮平均值，包含首轮的模型加载开销。

| 工作流 | 帧数 | 平均执行用时（秒） | 平均采样（秒） | 平均视频解码（秒） | 整卡 HBM 峰值均值（GiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| I2V | 124 | 265.14 | 233.04 | 16.47 | 61.53 |
| T2V | 124 | 234.67 | 204.42 | 16.61 | 59.60 |
