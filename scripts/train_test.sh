export GEOVLA_LLM_PATH=/root/code/geovla.code/llama-tokenizer
# ===== 保证完全离线，不从 HuggingFace 下载任何权重 =====
# 关闭 hf_transfer（环境里可能没装该包，会导致报错）
unset HF_HUB_ENABLE_HF_TRANSFER
# 开启 HF 离线模式：强制只使用本地缓存/路径，任何缺失文件直接报错而非联网下载
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
torchrun --standalone --nnodes 1 --nproc-per-node 2 train.py \
  --pretrained_checkpoint /mnt/data/hq_workspace/openvla/openvla/openvla-7b-prismatic/checkpoints/step-295000-epoch-40-loss=0.2200.pt \
  --vla.type prism-dinosiglip-224px+oxe+diffusion \
  --vla.data_mix libero_10_state_pc_no_noop \
  --vla.expected_world_size 2 \
  --vla.global_batch_size 2 \
  --vla.per_device_batch_size 1 \
  --vla.max_steps 100 \
  --vla.shuffle_buffer_size 128 \
  --vla.learning_rate 2e-5 \
  --vla.freeze_vision_backbone True \
  --vla.freeze_llm_backbone True \
  --vla.unfreeze_last_llm_layer False \
  --vla.enable_gradient_checkpointing True \
  --data_root_dir /home/ubuntu/datasets/geovla_test \
  --run_root_dir /home/ubuntu/code/geovla.code/logs/ \
  --run_id libero10_smoke_bs1 \
  --image_aug False \
  --save_interval 20 \
  --repeated_diffusion_steps 8 \
  --future_action_window_size 15 \
  --action_model_type DiT-S \
  --is_resume False \
  --load_depth True \
  --depth_type dit_condition_self \
  --proprio_type vlm_condition@9 \
  --load_wrist False \
  --wrist_first False
