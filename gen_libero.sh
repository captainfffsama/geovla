export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0

python /data/workspaces/geovla.code/scripts/generate_libero_geovla_data.py \
  --libero_task_suite libero_10 \
  --libero_raw_data_dir /data/tmp/test_libero/datasets/libero_100/libero_10 \
  --output_dir /data/tmp/test_libero/test \
  --dataset_name libero_10_state_pc_no_noop \
  --task_id 0 \
  --max_demos 3 \
  --resolution 224 \
  --visualize \
  --video_path /tmp/libero_task0.mp4 \
  --overwrite
