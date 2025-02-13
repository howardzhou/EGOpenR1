# NUM_GPUS=8
# MODEL=/home/ubuntu/open-r1/data/Qwen2.5-3B-Open-R1-GRPO/checkpoint-50
# MODEL_ARGS="pretrained=$MODEL,dtype=float16,data_parallel_size=$NUM_GPUS,max_model_length=32768,gpu_memory_utilisation=0.8"
# TASK=aime24
# OUTPUT_DIR=data/evals/$MODEL

# lighteval vllm $MODEL_ARGS "custom|$TASK|0|0" \
#     --custom-tasks src/open_r1/evaluate.py \
#     --use-chat-template \
#     --system-prompt="Please reason step by step, and put your final answer within \boxed{}." \
#     --output-dir $OUTPUT_DIR 
# 0 50 100 150 200 250 300 350 400 450 500 550 600 646
# number=$1
# device=$2
device=0
for number in 300 600 900 1200 1500 1552; do
    MODEL=/data/Qwen2.5-7B-Open-R1-Distill-open-thoughts-114k/checkpoint-$number
    echo $device
    # MODEL=/home/ubuntu/open-r1/data/Qwen2.5-3B-Open-R1-GRPO/checkpoint-250
    MODEL_ARGS="pretrained=$MODEL,dtype=float16,max_model_length=32768,gpu_memory_utilisation=0.8"
    TASK=math_500 # math_500, aime24
    OUTPUT_DIR=/data/evals/$TASK/$MODEL
    mkdir -p $OUTPUT_DIR

    CUDA_VISIBLE_DEVICES=$device lighteval vllm $MODEL_ARGS "custom|$TASK|0|0" \
        --custom-tasks src/open_r1/evaluate.py \
        --use-chat-template \
        --save-details \
        --system-prompt="Please reason step by step, and put your final answer within \boxed{}." \
        --output-dir $OUTPUT_DIR 2>&1 | tee $OUTPUT_DIR/log.txt &
    device=$((device + 1))
done