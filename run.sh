# accelerate launch --config_file configs/zero3.yaml src/open_r1/grpo.py \
#     --output_dir Qwen2.5-3B-GRPO \
#     --model_name_or_path /home/ubuntu/models/Qwen2.5-3B \
#     --dataset_name AI-MO/NuminaMath-TIR \
#     --max_prompt_length 512 \
#     --per_device_train_batch_size 1 \
#     --gradient_accumulation_steps 16 \
#     --logging_steps 1 \
#     --bf16 \
#     --num_generations 4 \
#     --max_completion_length 512 #\
#     # --gradient_checkpointing 

# ACCELERATE_LOG_LEVEL=info accelerate launch --config_file recipes/accelerate_configs/zero3.yaml --num_processes=7 src/open_r1/grpo.py --config recipes/qwen/Qwen2.5-3B-Instruct/grpo/confg_full.yaml
# ACCELERATE_LOG_LEVEL=info accelerate launch --config_file recipes/accelerate_configs/zero3.yaml src/open_r1/sft.py --config recipes/qwen/Qwen2.5-3B-Instruct/sft/config_full.yaml
# ACCELERATE_LOG_LEVEL=info accelerate launch --config_file recipes/accelerate_configs/zero3.yaml src/open_r1/sft.py --config recipes/qwen/Qwen2.5-7B-Instruct-FT/sft/config_full.yaml
ACCELERATE_LOG_LEVEL=info accelerate launch --config_file recipes/accelerate_configs/zero3.yaml src/open_r1/sft.py --config recipes/qwen/Qwen2.5-7B-Instruct/sft/config_OpenR1-Math-220k.yaml

# accelerate launch --config_file configs/zero3.yaml --num_processes=7 src/open_r1/grpo.py \
#     --output_dir Qwen2.5-3B-GRPO \
#     --model_name_or_path /home/ubuntu/models/Qwen2.5-3B \
#     --dataset_name AI-MO/NuminaMath-TIR \
#     --max_prompt_length 512 \
#     --max_completion_length 1024 \
#     --per_device_train_batch_size 1 \
#     --gradient_accumulation_steps 16 \
#     --logging_steps 1 \
#     --bf16 \
#     --use_vllm \
#     --vllm_device auto \
#     --vllm_gpu_memory_utilization 0.7

# accelerate launch --config_file configs/zero3.yaml 
# python src/open_r1/test_parser.py \
#     --output_dir DeepSeek-R1-Distill-Qwen-1.5B-GRPO \
#     --model_name_or_path deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
#     --dataset_name AI-MO/NuminaMath-TIR \
#     --max_prompt_length 256 \
#     --per_device_train_batch_size 1 \
#     --gradient_accumulation_steps 16 \
#     --logging_steps 10 \
#     --bf16

# accelerate launch --config_file configs/ddp.yaml src/open_r1/grpo.py \
#     --output_dir DeepSeek-R1-Distill-Qwen-1.5B-GRPO \
#     --model_name_or_path deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
#     --dataset_name AI-MO/NuminaMath-TIR \
#     --max_prompt_length 256 \
#     --per_device_train_batch_size 1 \
#     --gradient_accumulation_steps 16 \
#     --logging_steps 10 \
#     --bf16