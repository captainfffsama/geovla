# GeoVLA + LIBERO 环境搭建与数据生成记录

## 目标

在 LIBERO 原始演示数据上生成 GeoVLA 可读取的 TFDS/RLDS 数据集：主视角 RGB、主视角点云、9 维机器人状态、动作和语言指令；不包含腕部相机。数据集名使用 `libero_10_state_pc_no_noop`。

## 1. 修复 LIBERO 的导入

`pip list` 中显示 `libero` 不代表包一定可导入。LIBERO 使用命名空间目录，`setup.py` 应使用：

```python
from setuptools import find_namespace_packages, setup
# ...
packages=find_namespace_packages(include=["libero*"])
```

随后在 GeoVLA 环境重装：

```bash
conda run -n geovla python -m pip install -e /data/workspaces/LIBERO --no-deps
conda run -n geovla python -c "import libero; from libero.libero import benchmark; print('OK')"
```

顶层 `libero.__file__` 为 `None` 是命名空间包的正常现象。

## 2. 下载原始数据

LIBERO 官方下载脚本中，`libero_100` 的原始链接为：

```text
https://utexas.box.com/shared/static/cv73j8zschq8auh9npzt876fdc1akvmk.zip
```

可用 `wget`、`aria2c` 等工具下载后解压；生成 `libero_10` 时，将 `--libero_raw_data_dir` 指向解压目录中的 `libero_10`。

## 3. 关键依赖与版本兼容

生成脚本需要 `tensorflow==2.15.*`、`tensorflow-datasets==4.9.*`、`dlimp`、`imageio-ffmpeg`，以及 LIBERO/robosuite/mujoco。

若 `tensorflow_datasets` 导入时报 `cannot import name 'runtime_version' from google.protobuf`，固定兼容组合：

```bash
python -m pip install --force-reinstall --no-deps \
  'protobuf==4.20.3' 'tensorflow-metadata==1.15.0'
```

Gym、TensorRT、robosuite macro 等日志在本流程中均为警告，不是数据生成失败的直接原因。

## 4. 生成数据

脚本为 `scripts/generate_libero_geovla_data.py`。它回放 HDF5 轨迹并写入 TFDS：`image`、`base_pc`、`state`、`action`、`language_instruction`。`state` 顺序必须为 `eef_pos(3) + eef_quat(4) + gripper_qpos(2)`，即 9 维。

```bash
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
python scripts/generate_libero_geovla_data.py \
  --libero_task_suite libero_10 \
  --libero_raw_data_dir /data/tmp/test_libero/datasets/libero_100/libero_10 \
  --output_dir /data/tmp/test_libero/test \
  --dataset_name libero_10_state_pc_no_noop \
  --task_id 0 --max_demos 3 --resolution 224 \
  --video_path /tmp/libero_task0.mp4 --overwrite
```

输出应位于：

```text
/data/tmp/test_libero/test/libero_10_state_pc_no_noop/1.0.0/
```

其中包含 `dataset_info.json`、`features.json` 和 `*.tfrecord-*`。早期生成的数据 state 顺序不正确，应在脚本修正后加 `--overwrite` 重新生成。

## 5. 回放和 TFDS 常见问题

`--visualize` 会在 MuJoCo/EGL 同一进程启动 Matplotlib GUI，可能触发段错误。优先移除该参数，使用 `--video_path` 回放生成的视频。

TFDS 默认会访问 Google Cloud 的公共数据集元数据；无外网时会反复等待约 60 秒，且输出目录在构建完成前看似为空。脚本应禁用 GCS：设置 `tensorflow_datasets.core.utils.gcs_utils._is_gcs_disabled = True`，并在 `DownloadConfig` 中设置 `try_download_gcs=False`。这不会影响本地 TFRecord 写入。

## 6. GeoVLA 单卡训练

配置中已有同名 mixture，主视角使用 `image` 和 `base_pc`，腕部键为 `None`。9 维状态必须通过 `--proprio_type vlm_condition@9` 保留：没有 `@9` 会被视为不使用 proprio。

```bash
export HF_TOKEN=<你的 HuggingFace Token>
export WANDB_MODE=disabled

torchrun --standalone --nnodes 1 --nproc-per-node 1 scripts/train.py \
  --pretrained_checkpoint /path/to/openvla-7b-prismatic/checkpoint.pt \
  --vla.type prism-dinosiglip-224px+oxe+diffusion \
  --vla.data_mix libero_10_state_pc_no_noop \
  --vla.expected_world_size 1 --vla.global_batch_size 1 --vla.per_device_batch_size 1 \
  --vla.max_steps 100 --vla.shuffle_buffer_size 128 --vla.learning_rate 2e-5 \
  --vla.freeze_vision_backbone True --vla.freeze_llm_backbone True \
  --vla.unfreeze_last_llm_layer False --vla.enable_gradient_checkpointing True \
  --data_root_dir /data/tmp/test_libero/test \
  --run_root_dir /data/tmp/test_libero/runs --run_id libero10_smoke_bs1 \
  --image_aug False --save_interval 20 \
  --repeated_diffusion_steps 1 --future_action_window_size 0 --action_model_type DiT-S \
  --is_resume False --load_depth True --depth_type dit_condition_self \
  --proprio_type vlm_condition@9 --load_wrist False --wrist_first False
```

## 7. 低显存原则

先以单任务、3 条 demo、100 step 做端到端检查。单卡 batch size 为 1 时，冻结视觉和 LLM 主干并开启梯度检查点；GeoVLA 的 action、state 和 depth 模块仍会训练。确认数据读取、loss 和 checkpoint 正常后，再逐步增加轨迹数量和训练步数。
