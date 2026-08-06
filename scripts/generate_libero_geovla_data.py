#!/usr/bin/env python3
"""Replay LIBERO demonstrations and write GeoVLA-compatible RLDS data.

This script intentionally uses only the LIBERO ``agentview`` camera.  It
replays the official HDF5 demonstrations in LIBERO, records RGB, depth-derived
world-frame point clouds, robot state, actions, and language, and writes a
TFDS/RLDS dataset that GeoVLA's OXE loader can consume.

The LIBERO and TensorFlow dependencies are imported lazily so this file can be
checked from the GeoVLA environment.  Run it in an environment where LIBERO,
robosuite, h5py, tensorflow, and tensorflow_datasets are installed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libero_task_suite", default="libero_10",
                        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
                        help="LIBERO suite used to locate tasks and HDF5 demonstrations.")
    parser.add_argument("--libero_raw_data_dir", type=Path, required=True,
                        help="Directory containing <task_name>_demo.hdf5 files.")
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="TFDS data directory. A dataset directory is created below it.")
    parser.add_argument("--dataset_name", default="libero_10_state_pc_no_noop",
                        help="TFDS name. Use a registered GeoVLA name or add it to the OXE registry.")
    parser.add_argument("--task_id", type=int, default=None,
                        help="Only process one task. Omit to process the complete suite.")
    parser.add_argument("--max_demos", type=int, default=None,
                        help="Maximum demonstrations per task; useful for a smoke run.")
    parser.add_argument("--resolution", type=int, default=224,
                        help="Square agentview RGB/depth resolution.")
    parser.add_argument("--warmup_steps", type=int, default=10,
                        help="Dummy steps after setting the initial simulator state.")
    parser.add_argument("--no_noop_filter", action="store_true",
                        help="Keep stationary actions. By default no-op actions are removed.")
    parser.add_argument("--visualize", action="store_true",
                        help="Show a live RGB/depth/point-cloud preview while replaying.")
    parser.add_argument("--video_path", type=Path, default=None,
                        help="Optional MP4/GIF path for the most recently replayed episode.")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Optional maximum replay steps per demonstration.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing an existing TFDS dataset directory.")
    return parser.parse_args()


def is_noop(action: np.ndarray, previous: Optional[np.ndarray], threshold: float = 1e-4) -> bool:
    """Match the LIBERO/OpenVLA no-op definition while preserving gripper moves."""
    action = np.asarray(action)
    if previous is None:
        return np.linalg.norm(action[:-1]) < threshold
    return np.linalg.norm(action[:-1]) < threshold and action[-1] == previous[-1]


def _get_real_depth(sim: Any, depth: np.ndarray) -> np.ndarray:
    """Convert robosuite's normalized depth image to meters when possible."""
    try:
        from robosuite.utils.camera_utils import get_real_depth_map

        return np.asarray(get_real_depth_map(sim, depth), dtype=np.float32)
    except (ImportError, AttributeError):
        # Some LIBERO/robosuite versions already return metric depth.
        return np.asarray(depth, dtype=np.float32)


def _camera_intrinsics(sim: Any, camera_name: str, height: int, width: int) -> np.ndarray:
    from robosuite.utils.camera_utils import get_camera_intrinsic_matrix

    try:
        return np.asarray(get_camera_intrinsic_matrix(sim, camera_name, height, width), dtype=np.float32)
    except TypeError:
        model = sim.model
        fovy = float(model.cam_fovy[model.camera_name2id(camera_name)])
        return np.asarray(get_camera_intrinsic_matrix(model, camera_name, fovy, height, width), dtype=np.float32)


def _camera_extrinsics(sim: Any, camera_name: str) -> np.ndarray:
    """Return camera-to-world extrinsics using robosuite's world-to-camera API."""
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix

    world_to_camera = np.asarray(get_camera_extrinsic_matrix(sim, camera_name), dtype=np.float32)
    return np.linalg.inv(world_to_camera)


def depth_to_world_pc(depth: np.ndarray, intrinsics: np.ndarray, camera_to_world: np.ndarray) -> np.ndarray:
    """Project a metric depth image into an ``[H, W, 3]`` world-frame point cloud."""
    height, width = depth.shape
    yy, xx = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
    z = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(z) & (z > 1e-5)
    x = (xx - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (yy - intrinsics[1, 2]) * z / intrinsics[1, 1]
    camera_xyz = np.stack((x, y, z), axis=-1)
    homogeneous = np.concatenate((camera_xyz, np.ones((height, width, 1), dtype=np.float32)), axis=-1)
    world_xyz = homogeneous @ camera_to_world.T
    world_xyz = world_xyz[..., :3].astype(np.float32)
    world_xyz[~valid] = 0.0
    return world_xyz


def get_robot_state(obs: Dict[str, Any]) -> np.ndarray:
    """Return ``EEF position + quaternion + gripper`` in the GeoVLA order.

    GeoVLA binarizes the final proprioception value as the gripper state, so
    gripper coordinates must be the trailing entries rather than a prefix.
    """
    return np.concatenate((
        np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1),
        np.asarray(obs["robot0_eef_quat"], dtype=np.float32).reshape(-1),
        np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1),
    )).astype(np.float32)


def _make_env(task: Any, resolution: int) -> Any:
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.utils import get_libero_path

    bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_file),
        camera_names=["agentview"],
        camera_heights=resolution,
        camera_widths=resolution,
        camera_depths=True,
    )
    return env


def _obs_rgb_depth(obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    rgb_key = "agentview_image"
    depth_key = "agentview_depth"
    if rgb_key not in obs or depth_key not in obs:
        raise KeyError(f"Expected {rgb_key!r} and {depth_key!r}; available keys: {sorted(obs)}")
    # MuJoCo commonly returns images upside down in the off-screen renderer.
    rgb = np.ascontiguousarray(np.asarray(obs[rgb_key])[::-1, ::-1, :3], dtype=np.uint8)
    depth = np.asarray(obs[depth_key])[::-1, ::-1]
    if depth.ndim == 3:
        depth = depth[..., 0]
    return rgb, np.ascontiguousarray(depth, dtype=np.float32)


def _preview(rgb: np.ndarray, depth: np.ndarray, pc: np.ndarray, title: str) -> None:
    import matplotlib.pyplot as plt

    if not hasattr(_preview, "figure"):
        _preview.figure, _preview.axes = plt.subplots(1, 3, figsize=(13, 4))
        _preview.images = [ax.imshow(np.zeros_like(rgb)) for ax in _preview.axes[:2]]
        _preview.cloud = _preview.axes[2].scatter([], [], s=1)
        _preview.axes[0].set_title("agentview RGB")
        _preview.axes[1].set_title("depth (m)")
        _preview.axes[2].set_title("world point cloud")
        _preview.axes[2].set_xlabel("X")
        _preview.axes[2].set_ylabel("Z")
        plt.ion()
    _preview.images[0].set_data(rgb)
    _preview.images[1].set_data(np.ma.masked_where(depth <= 0, depth))
    _preview.images[1].set_clim(0, max(1.0, float(np.percentile(depth[depth > 0], 99)) if np.any(depth > 0) else 1.0))
    points = pc.reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    points = points[:: max(1, len(points) // 5000)] if len(points) else points
    _preview.cloud.set_offsets(points[:, [0, 2]] if len(points) else np.empty((0, 2)))
    _preview.figure.suptitle(title)
    _preview.figure.canvas.draw_idle()
    _preview.figure.canvas.flush_events()
    plt.pause(0.001)


def _video_writer(path: Optional[Path]) -> Any:
    if path is None:
        return None
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise RuntimeError("--video_path requires imageio; install imageio and imageio-ffmpeg.") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(path, fps=20)


def replay_demo(
    env: Any,
    demo: Any,
    task_language: str,
    intrinsics: np.ndarray,
    camera_to_world: np.ndarray,
    args: argparse.Namespace,
    video_path: Optional[Path],
) -> Optional[Dict[str, Any]]:
    actions = np.asarray(demo["actions"], dtype=np.float32)
    simulator_states = np.asarray(demo["states"])
    env.reset()
    env.set_init_state(simulator_states[0])
    obs = None
    for _ in range(args.warmup_steps):
        obs, _, _, _ = env.step(np.zeros(7, dtype=np.float32).tolist())
    if obs is None:
        obs = env.reset()

    images: List[np.ndarray] = []
    pcs: List[np.ndarray] = []
    states: List[np.ndarray] = []
    kept_actions: List[np.ndarray] = []
    previous: Optional[np.ndarray] = None
    writer = _video_writer(video_path)
    try:
        for step_id, action in enumerate(actions[:args.max_steps]):
            if not args.no_noop_filter and is_noop(action, previous):
                continue
            rgb, raw_depth = _obs_rgb_depth(obs)
            depth = _get_real_depth(env.sim, raw_depth)
            pc = depth_to_world_pc(depth, intrinsics, camera_to_world)
            images.append(rgb)
            pcs.append(pc)
            states.append(get_robot_state(obs))
            kept_actions.append(action.copy())
            previous = action.copy()
            if args.visualize:
                _preview(rgb, depth, pc, f"{task_language} | step={step_id}")
            if writer is not None:
                writer.append_data(rgb)
            obs, _, done, _ = env.step(action.tolist())
            if done:
                break
    finally:
        if writer is not None:
            writer.close()

    if not kept_actions:
        return None
    return {
        "image": np.stack(images).astype(np.uint8),
        "base_pc": np.stack(pcs).astype(np.float32),
        "state": np.stack(states).astype(np.float32),
        "action": np.stack(kept_actions).astype(np.float32),
        "language_instruction": task_language.encode("utf-8"),
    }


def _tfds_builder(dataset_name: str, episodes: Sequence[Dict[str, Any]], resolution: int, data_dir: Path) -> Any:
    import tensorflow as tf
    import tensorflow_datasets as tfds

    class_name = dataset_name

    def info(self: Any) -> Any:
        return tfds.core.DatasetInfo(
            builder=self,
            description="LIBERO demonstrations replayed for GeoVLA.",
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset({
                    "observation": tfds.features.FeaturesDict({
                        "image": tfds.features.Image(shape=(resolution, resolution, 3)),
                        "base_pc": tfds.features.Tensor(shape=(resolution, resolution, 3), dtype=tf.float32),
                        "state": tfds.features.Tensor(shape=(9,), dtype=tf.float32),
                    }),
                    "action": tfds.features.Tensor(shape=(7,), dtype=tf.float32),
                    "is_first": tfds.features.Scalar(dtype=tf.bool),
                    "is_last": tfds.features.Scalar(dtype=tf.bool),
                    "is_terminal": tfds.features.Scalar(dtype=tf.bool),
                    "reward": tfds.features.Scalar(dtype=tf.float32),
                    "discount": tfds.features.Scalar(dtype=tf.float32),
                    "language_instruction": tfds.features.Text(),
                }),
                "episode_metadata": tfds.features.FeaturesDict({
                    "task_suite": tfds.features.Text(),
                }),
            }),
            supervised_keys=None,
            homepage="https://github.com/Lifelong-Robot-Learning/LIBERO",
        )

    def split_generators(self: Any, dl_manager: Any) -> Dict[str, Any]:
        return {"train": self._generate_examples(episodes)}

    def generate_examples(self: Any, data: Sequence[Dict[str, Any]]) -> Iterable[Tuple[str, Dict[str, Any]]]:
        for episode_id, episode in enumerate(data):
            length = len(episode["action"])
            language = episode["language_instruction"].decode("utf-8")
            steps = []
            for index in range(length):
                steps.append({
                    "observation": {
                        "image": episode["image"][index],
                        "base_pc": episode["base_pc"][index],
                        "state": episode["state"][index],
                    },
                    "action": episode["action"][index],
                    "is_first": index == 0,
                    "is_last": index == length - 1,
                    "is_terminal": index == length - 1,
                    "reward": float(index == length - 1),
                    "discount": 1.0,
                    "language_instruction": language,
                })
            yield str(episode_id), {
                "steps": steps,
                "episode_metadata": {"task_suite": "libero"},
            }

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        super(dynamic_builder, self).__init__(*args, **kwargs)

    dynamic_builder = type(class_name, (tfds.core.GeneratorBasedBuilder,), {
        "VERSION": tfds.core.Version("1.0.0"),
        "_info": info,
        "_split_generators": split_generators,
        "_generate_examples": generate_examples,
    })
    return dynamic_builder(data_dir=str(data_dir))


def write_tfds(dataset_name: str, episodes: Sequence[Dict[str, Any]], output_dir: Path, resolution: int,
               overwrite: bool) -> None:
    import tensorflow_datasets as tfds
    from tensorflow_datasets.core.utils import gcs_utils

    # TFDS also probes GCS while initializing an unregistered custom builder.
    # This private switch is needed in TFDS 4.9.x in addition to
    # DownloadConfig(try_download_gcs=False).
    gcs_utils._is_gcs_disabled = True

    if not episodes:
        raise RuntimeError("No successful episodes were collected.")
    builder = _tfds_builder(dataset_name, episodes, resolution, output_dir)
    target = output_dir / dataset_name
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; pass --overwrite to replace it.")
    # This local custom builder must not query the public TFDS GCS bucket.
    download_config = tfds.download.DownloadConfig(
        try_download_gcs=False,
        download_mode=(
            tfds.download.GenerateMode.FORCE_REDOWNLOAD
            if overwrite
            else tfds.download.GenerateMode.REUSE_DATASET_IF_EXISTS
        ),
    )
    builder.download_and_prepare(
        download_dir=str(output_dir / ".downloads"), download_config=download_config
    )
    print(f"Wrote TFDS dataset: {target}")
    print(f"Episodes: {len(episodes)}, transitions: {sum(len(e['action']) for e in episodes)}")
    print("GeoVLA config: image='image', base_pc='base_pc', state='state', no wrist camera")


def main() -> None:
    args = parse_args()
    import h5py
    from libero.libero import benchmark

    benchmark_dict = benchmark.get_benchmark_dict()
    suite = benchmark_dict[args.libero_task_suite]()
    task_ids = [args.task_id] if args.task_id is not None else range(suite.n_tasks)
    episodes: List[Dict[str, Any]] = []
    for task_id in task_ids:
        task = suite.get_task(task_id)
        env = _make_env(task, args.resolution)
        env.seed(0)
        try:
            intrinsics = _camera_intrinsics(env.sim, "agentview", args.resolution, args.resolution)
            camera_to_world = _camera_extrinsics(env.sim, "agentview")
            h5_path = args.libero_raw_data_dir / f"{task.name}_demo.hdf5"
            if not h5_path.exists():
                raise FileNotFoundError(f"Missing demonstration file: {h5_path}")
            with h5py.File(h5_path, "r") as source:
                demos = source["data"]
                demo_names = sorted(demos.keys())[:args.max_demos]
                for demo_name in demo_names:
                    video_path = args.video_path if args.video_path and len(episodes) == 0 else None
                    print(f"Replaying {args.libero_task_suite}/{task_id}/{demo_name}: {task.language}")
                    episode = replay_demo(env, demos[demo_name], task.language, intrinsics, camera_to_world, args, video_path)
                    if episode is not None:
                        episodes.append(episode)
        finally:
            env.close()
    write_tfds(args.dataset_name, episodes, args.output_dir, args.resolution, args.overwrite)


if __name__ == "__main__":
    main()
