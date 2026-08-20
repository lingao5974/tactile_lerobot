# LeRobot 环境搭建与验证

本项目当前机器上已经存在可用的 LeRobot conda 环境：

```bash
conda activate lerobot05
```

已验证的关键版本：

```text
Python      3.12.13
LeRobot     0.5.0
PyTorch     2.10.0
TorchVision 0.25.0
TorchCodec  0.10.0
pyarrow     24.0.0
pandas      3.0.3
ffmpeg      7.1.1
```

## 官方推荐安装流程

Hugging Face 官方 LeRobot 文档当前推荐使用 conda/miniforge 管理环境，并创建 Python 3.12 环境：

```bash
conda create -y -n lerobot python=3.12
conda activate lerobot
conda install -y ffmpeg -c conda-forge
pip install lerobot
```

如果需要完整功能，可以安装：

```bash
pip install "lerobot[all]"
```

如果要从源码开发：

```bash
git clone https://github.com/huggingface/lerobot.git ~/lerobot
cd ~/lerobot
pip install -e .
```

本机当前 `lerobot` 环境就是源码 editable 安装，源码位置为：

```text
/home/iflytek/lerobot
```

## 在本项目里使用

进入项目：

```bash
cd /home/iflytek/work/tactile_lerobot
conda activate lerobot05
```

转换当前触觉数据为 LeRobot v0.5.0/v3.0 官方目录格式：

```bash
python scripts/convert_to_lerobot.py --input data --output lerobot_dataset --overwrite --print-samples 1
```

当前默认的 `observation.state` 和 `action` 每个 90Hz 步长都是 13 维：

```text
joint_1 ... joint_6, gripper,
sensor_right_fx, sensor_right_fy, sensor_right_fz,
sensor_left_fx, sensor_left_fy, sensor_left_fz
```

力数据直接读取每个 episode 的原始 `tactile_force.csv`，不做力估计、接触状态派生或滤波。

输出目录只包含官方 loader 需要的文件：

```text
meta/info.json
meta/tasks.parquet
meta/episodes/chunk-000/file-000.parquet
data/chunk-000/file-*.parquet
videos/observation.images.camera_f/chunk-000/file-*.mp4
videos/observation.images.camera_l/chunk-000/file-*.mp4
videos/observation.tactile_videos.sensor_left.{defm,depth,raw,shear}/chunk-000/file-*.mp4
videos/observation.tactile_videos.sensor_right.{defm,depth,raw,shear}/chunk-000/file-*.mp4
```

转换器已删除力估计、力滤波和夹爪派生特征接口，只保留原始数据直接打包。

如果训练时需要写入文本 prompt，可以在打包时传入：

```bash
python scripts/convert_to_lerobot.py --input data --output lerobot_dataset --overwrite --prompt "pick up the object with tactile feedback" --print-samples 1
```

如果希望 `action` 输出更长的 90Hz 片段，例如 30 帧：

```bash
python scripts/convert_to_lerobot.py --input data --output lerobot_dataset --overwrite --action-chunk-size 30 --print-samples 1
```

建议打包时选择一个训练/查看时可能用到的最大 action 长度，例如 30 或 60。之后如果只需要更短的 action，可以在 DataLoader/界面层直接切片，不需要重新打包：

只有当你需要的 action 长度超过当前已打包长度时，才需要重新运行转换脚本。

采样规则：

```text
第 N 帧相机图像 -> 第 3N, 3N+1, 3N+2 行 90Hz robot/tactile 数据
触觉视频按 LeRobot v0.5.0 标准 video feature 写入；每个 30Hz 样本按 timestamp 读取对应的 90Hz 触觉视频帧。
```

脚本不会使用 `sync_index.csv`，因为需求中明确说明同步文件信息不要。

用官方 LeRobotDataset 验证：

```bash
HF_DATASETS_CACHE=/tmp/hf_datasets_cache HF_HOME=/tmp/hf_home python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; ds=LeRobotDataset('local/tactile_lerobot', root='lerobot_dataset'); item=ds[0]; print(len(ds), item['observation.state'].shape, item['action'].shape, item['observation.images.camera_f'].shape, item['observation.tactile_videos.sensor_left.raw'].shape)"
```

## 一键验证

```bash
python scripts/check_lerobot_env.py
```

如果输出 `OK`，说明当前环境能完成本项目的数据转换和基础 LeRobot 导入。

## 注意

当前验证结果中 `torch.cuda.is_available()` 为 `False`。这不影响数据转换和 CPU 测试；如果后续要训练策略模型，需要再检查 NVIDIA 驱动、CUDA、PyTorch CUDA 版本和显卡可见性。

参考官方文档：

- https://huggingface.co/docs/lerobot/en/installation
