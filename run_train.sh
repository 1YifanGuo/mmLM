#!/bin/bash

export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7

accelerate launch --config_file accelerate_config.yaml train_mm_qwen3vl.py --experiment basic --run_all --use_lora --decouple_stage1

accelerate launch --config_file accelerate_config.yaml train_mm_qwen3vl.py --experiment cross_user --run_all --use_lora --decouple_stage1

accelerate launch --config_file accelerate_config.yaml train_mm_qwen3vl.py --experiment cross_scene --run_all --use_lora --decouple_stage1

accelerate launch --config_file accelerate_config.yaml train_mm_qwen3vl.py --experiment cross_user_cross_scene --run_all --use_lora --decouple_stage1
