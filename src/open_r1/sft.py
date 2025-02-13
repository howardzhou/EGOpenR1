# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Supervised fine-tuning script for decoder language models.

Usage:

# One 1 node of 8 x H100s
accelerate launch --config_file=configs/zero3.yaml src/open_r1/sft.py \
    --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
    --dataset_name HuggingFaceH4/Bespoke-Stratos-17k \
    --learning_rate 2.0e-5 \
    --num_train_epochs 1 \
    --packing \
    --max_seq_length 4096 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing \
    --bf16 \
    --logging_steps 5 \
    --eval_strategy steps \
    --eval_steps 100 \
    --output_dir data/Qwen2.5-1.5B-Open-R1-Distill
"""

import logging
import os
import sys

import datasets
import torch
import transformers
import multiprocessing
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer, set_seed
from transformers.trainer_utils import get_last_checkpoint

from open_r1.configs import SFTConfig
from open_r1.utils.callbacks import get_callbacks
from trl import (
    ModelConfig,
    ScriptArguments,
    SFTTrainer,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)


logger = logging.getLogger(__name__)


def main(script_args, training_args, model_args):
    # Set seed for reproducibility
    set_seed(training_args.seed)

    ###############
    # Setup logging
    ###############
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log on each process a small summary
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f" distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Model parameters {model_args}")
    logger.info(f"Script parameters {script_args}")
    logger.info(f"Data parameters {training_args}")

    # Check for last checkpoint
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")

    ################
    # Load datasets
    ################
    def process(row): 
        roles = []
        contents = []
        if "reasoning" in row or "answer" in row:
            system_message = "Your role as an assistant involves thoroughly exploring questions through a systematic long thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution. In the Thought section, detail your reasoning process using the specified format: <|begin_of_thought|> {thought with steps separated with '\n\n'} <|end_of_thought|> Each step should include detailed considerations such as analisying questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The solution should remain a logical, accurate, concise expression style and detail necessary step needed to reach the conclusion, formatted as follows: <|begin_of_solution|> {final formatted, precise, and clear solution} <|end_of_solution|> Now, try to solve the following question through the above guidelines:"
            roles.append("system")
            contents.append(system_message)
        for item in row["messages"]:
            roles.append(item["role"])
            contents.append(item["content"])
        if "reasoning" in row and row["reasoning"]:
            roles.append("assistant")
            contents.append("\n<|begin_of_thought|>\n" + row['reasoning'] + "\n<|end_of_thought|>\n")
        if "answer" in row and row["answer"]:
            roles.append("assistant")
            contents.append("\n<|begin_of_solution|>\n" + row['answer'] + "\n<|end_of_solution|>\n")
        row["roles"] = roles
        row["contents"] = contents        
        return row  

    def process_open_thoughts(row): 
        roles = []
        contents = []
        if "system" in row:
            roles.append("system")
            contents.append(row["system"])
        for item in row["conversations"]:
            roles.append(item["from"])
            contents.append(item["value"])
        row["roles"] = roles
        row["contents"] = contents        
        return row  

    from itertools import zip_longest

    def process_openr1_math(row): 
        roles = ["system", "assisstant"]
        contents = [row['problem']]
        
        def nonetolist(x):
            if not x:
                return []
            return x
            
        for is_reasoning_complete, generations, correctness_math_verify, correctness_llama in zip_longest(nonetolist(row['is_reasoning_complete']), nonetolist(row['generations']), nonetolist(row['correctness_math_verify']), nonetolist(row['correctness_llama']), fillvalue=None):
            if correctness_math_verify or correctness_llama:
                if is_reasoning_complete:
                    contents.append(generations)
        if len(contents)==1:
            row['roles'] = []
            row['contents'] = []
        else:
            row['roles'] = roles
            row['contents'] = contents
        return row  

    ds_all = []
    if 'OpenR1-Math-220k' in script_args.dataset_name:
        dataset = load_dataset(script_args.dataset_name, split='default')
        dataset = dataset.map(process_openr1_math)
        dataset = dataset.filter(lambda x: x["roles"])
        remove_cols = [c for c in dataset.column_names if c not in ["roles","contents"]]
        dataset = dataset.remove_columns(remove_cols).train_test_split(test_size=0.01)
    elif 'OpenThoughts' in script_args.dataset_name:
        dataset = load_dataset(script_args.dataset_name, split='train')
        dataset = dataset.map(process_open_thoughts)
        remove_cols = [c for c in dataset.column_names if c not in ["roles","contents"]]
        dataset = dataset.remove_columns(remove_cols).train_test_split(test_size=0.01)
    else:
        for seg in script_args.dataset_config:
            _dataset = load_dataset(script_args.dataset_name, seg, split='train')
            _dataset = _dataset.map(  
                process,   
            )
            remove_cols = [c for c in _dataset.column_names if c not in ["roles","contents"]]
            ds_all.append(_dataset.remove_columns(remove_cols))
        dataset = concatenate_datasets(ds_all).shuffle(seed=42).train_test_split(test_size=0.01)

    def generate_message(row):
        messages = []
        for role, content in zip(row["roles"], row["contents"]):
            messages.append({"role": role, "content": content})
        return {"messages": messages}
        
    dataset = dataset.map(generate_message).remove_columns(["roles","contents"])
    print(dataset)

    ################
    # Load tokenizer
    ################
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code, use_fast=True
    )
    tokenizer.pad_token = tokenizer.eos_token

    ###################
    # Model init kwargs
    ###################
    logger.info("*** Initializing model kwargs ***")
    torch_dtype = (
        model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
    )
    quantization_config = get_quantization_config(model_args)
    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
    )
    training_args.model_init_kwargs = model_kwargs

    ############################
    # Initialize the SFT Trainer
    ############################
    trainer = SFTTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
        callbacks=get_callbacks(training_args, model_args),
    )

    ###############
    # Training loop
    ###############
    logger.info("*** Train ***")
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset[script_args.dataset_train_split])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    ##################################
    # Save model and create model card
    ##################################
    logger.info("*** Save model ***")
    trainer.save_model(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    # Save everything else on main process
    kwargs = {
        "finetuned_from": model_args.model_name_or_path,
        "dataset": list(script_args.dataset_name),
        "dataset_tags": list(script_args.dataset_name),
        "tags": ["open-r1"],
    }
    if trainer.accelerator.is_main_process:
        trainer.create_model_card(**kwargs)
        # Restore k,v cache for fast inference
        trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)

    ##########
    # Evaluate
    ##########
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        metrics = trainer.evaluate()
        metrics["eval_samples"] = len(dataset[script_args.dataset_test_split])
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    #############
    # push to hub
    #############
    if training_args.push_to_hub:
        logger.info("Pushing to hub...")
        trainer.push_to_hub(**kwargs)


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, SFTConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
