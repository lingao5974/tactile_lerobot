# Tactile LeRobot

用于将采集数据打包为 LeRobot v3 触觉数据集。打包内容包括双相机视频、左右触觉视频、机械臂与夹爪的状态和动作、原始触觉力、左右接触标签及任务文本。自动完成触觉增强，生成 `defm_change.mp4`。

## 安装

使用 Linux 和 Python 3.12。以下命令在本项目根目录执行，安装一次后即可在任意目录调用处理命令。

```bash
conda create -n tactile-data python=3.12 ffmpeg=7.1 -c conda-forge -y
conda activate tactile-data
# 安装已验证的 LeRobot 版本及其数据集依赖
python -m pip install "lerobot==0.5.0"

# 在 tactile_lerobot 项目根目录安装打包器和触觉模块
python -m pip install -e .
tactile-lerobot --help
```

本项目已验证 LeRobot **0.5.0**，其基础安装包含数据集读取依赖。触觉模块随本项目的 `pip install -e .` 一起安装。

关于 `.[dataset]` 的版本区别需要注意。新版 LeRobot 源码的数据集选项名为单数 `dataset`，在 **LeRobot 源码目录**中执行以下命令。

```bash
cd /path/to/lerobot
python -m pip install -e ".[dataset]"
```

该选项会安装该版本的数据集依赖。本项目当前的读取验证使用 LeRobot 0.5.0；新版源码的 `dataset` 选项适用于其自身版本，升级后的加载器需要重新验证。[新版依赖定义](https://github.com/huggingface/lerobot/blob/main/pyproject.toml)

检查安装是否正确。

```bash
ffmpeg -hide_banner -encoders | grep libx264
python -c "from importlib.metadata import version; from tactile_overlay import TactileProcessor; print('LeRobot', version('lerobot')); print('tactile module OK')"
```

## 使用

例如，将 `/data/raw/chips` 中的采集数据打包到 `/data/lerobot/chips`，任务为抓起薯片并放入盒子。

```bash
tactile-lerobot \
  "/workspace/mnt/lingao/data/sl_tactile/演示数据/1209_抓薯片_SL02_420" \
  --output "/workspace/mnt/lingao/data/sl_tactile/sl_tactile_change/1209_chip_SL02" \
  --prompt "pick up the chips and put it in the box" \
  --workers 16
```

第一个路径是原始采集目录，`--output` 是 LeRobot 输出目录，`--prompt` 是任务文本。将这三项替换为自己的内容，输出目录使用一个新目录。

触觉增强按 episode 使用独立进程并行处理。`--workers 16` 指定 16 个进程；不填写时按 CPU 资源自动选择，最多 16 个。CSV 对齐检查也在工作进程中完成，进度会显示复用数量、错误数和预计剩余时间。每个进程独立维护左右触觉基准，OpenCV 和视频编码限制为单线程。

默认跳过缺少文件的 episode，原因记录在工作目录的 `inventory.json` 和输出的 `meta/source_episodes.json`；使用 `--strict-incomplete` 可改为遇到缺件就停止。

打包时自动完成触觉增强、接触标记和数据校验。原始采集目录只读，中间结果默认写入同级 `chips_work/prepared`，校验通过后生成指定的 LeRobot 数据集。中断后可重跑相同命令，已经完成且校验通过的增强结果会复用。并行进程数和每条轨迹的进程号记录在 `prepared/enhancement_report.json`。

## 采集数据要求

每条 episode 需要以下文件。两个相机为 30 Hz，机器人 CSV、力 CSV 和触觉视频为 90 Hz。

```text
episode_YYYYMMDD_HHMMSS/
├── robot.csv
├── tactile_force.csv
├── sync_index.csv
├── videos/
│   ├── camera_f.mp4
│   └── camera_l.mp4
└── tactile_videos/
    ├── sensor_left/
    │   ├── defm.mp4
    │   ├── depth.mp4
    │   ├── raw.mp4
    │   └── shear.mp4
    └── sensor_right/             同样四个视频
```

| CSV | 必需列 |
| --- | --- |
| `robot.csv` | `sample_index`、`timestamp`、`joint_1` 至 `joint_6`、`gripper` |
| `tactile_force.csv` | `sample_index`、`timestamp`、左右各自的 `sensor_left_fx/fy/fz` 和 `sensor_right_fx/fy/fz` |
| `sync_index.csv` | `sample_index`、`timestamp`、`camera_f_video_frame`、`camera_l_video_frame` |

三份 CSV 行数一致，`sample_index` 从 0 连续递增，时间戳有限且单调不减。同步表第 `3i` 行的相机索引为 `i`，中间两行相机索引为空。每侧第 0 帧触觉作为无接触基准，因此采集应从空载开始。

## 触觉增强和输出

增强和接触检测的代码在 `src/tactile_overlay/`，视频处理在 `src/tactile_lerobot/enhance.py`。每侧生成 90 Hz 的 `defm_change.mp4`，并在 `robot_change.csv` 添加 `left_contact`、`right_contact`。

| 处理 | 默认参数 |
| --- | --- |
| 形变增强 | 噪声阈值 20，最小特征面积 2，增益 4，gamma 0.7，点半径 2 |
| 接触检测 | 差异阈值 18，最小连通面积 2，最小接触像素数 6 |

接触检测在图像增强和特征膨胀前完成。接触标签表示传感器接触响应。第一帧基准、图像差分、固定曲线和特征膨胀沿用原数据的处理方法。

![真实采集数据的原始形变与增强对比](assets/enhancement.png)

每个 30 Hz 样本的状态和动作均为 `[3, 15]`，保存对应的三个 90 Hz 子帧。15 列依次为六关节、夹爪、左接触、右接触、右侧 fx/fy/fz、左侧 fx/fy/fz。夹爪及关节沿用 CSV 原始单位。相同时间窗口的演示位置写入 state 和 action，数据集时间戳为 `frame_index / 30`。

```text
recordings_lerobot/
├── data/chunk-000/file-*.parquet
├── videos/<video_key>/chunk-000/file-*.mp4
└── meta/
    ├── info.json
    ├── stats.json
    ├── tasks.parquet
    ├── episodes/chunk-000/file-000.parquet
    └── source_episodes.json      源 episode 对照、缺件清单、尾部不足三行的计数
```

视频共 12 路，包含两路相机，以及每侧的 `defm`、`defm_change`、`depth`、`raw`、`shear`。官方加载器在每个样本时间戳返回每路一张图；状态和动作保有三个子帧。

## 验证

打包流程自动检查全部状态、动作、接触、时间戳、视频头和文件覆盖范围。报告保存在工作目录的 `validation.json`。

代码验证命令如下。

```bash
python -m unittest discover -s tests -v
```

源码来源见 [THIRD_PARTY.md](THIRD_PARTY.md)。
