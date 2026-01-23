import os
import json
#os.environ['CUDA_VISIBLE_DEVICES'] = '3'
os.environ['WANDB_MODE'] = 'disabled'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HUGGING_FACE_HUB_TOKEN'] = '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'
'''
CACHE_DIR = "/tmp/huggingface_cache"
os.environ['HF_HOME'] = CACHE_DIR
os.environ['HUGGINGFACE_HUB_CACHE'] = CACHE_DIR
os.environ['TRANSFORMERS_CACHE'] = CACHE_DIR
'''
# 这两行解决RTX 4000系列的问题
os.environ['NCCL_P2P_DISABLE'] = '1'
os.environ['NCCL_IB_DISABLE'] = '1'
os.environ.setdefault("MPLBACKEND", "Agg")
import yaml
import torch
import torch.nn as nn
import socket
import transformers
import math
from typing import Any, Dict, Optional, Tuple
from datetime import datetime
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_pt_utils import get_parameter_names
from utils.logger import get_log
from utils.dev_parse import load_config, print_dict_paths
from utils.finetune_utils import get_data
from utils.evaluate_utils import  MATH_DATASETS, COMMONSENSE_DATASETS, evaluate_dataset
from utils.train_utils import set_global_seed, convert_target_modules, get_trainable_params_numbers, print_delta_time, convert_lora_params_dtype
from mypeft.krona import replace_krona_linear
from mypeft.melora import replace_melora_linear
from mypeft.hira import replace_hira_linear
from mypeft.rora import (
    replace_rora_linear,
    set_rora_debug_channel,
    clear_rora_debug_channel,
    collect_rora_latent_parameters,
    RoraLinear,
)

def grab_gpu(log) -> None:
    """
    尝试抢占GPU显存，防止后续训练时因其他程序占用而失败

    先尝试抢占44G，失败则尝试20G，抢占后立即释放（不清空缓存）

    Args:
        log: 日志记录器
    """
    # 移除了 local_rank 判断，现在只要调用该函数就会执行抢占
    try:
        # 尝试抢占 44GB
        try:
            log.info("尝试抢占 44GB GPU 显存...")
            # 计算需要的 tensor 大小：44GB / 4 bytes per float32
            gb_to_bytes = 44 * 1024 * 1024 * 1024  
            num_elements = gb_to_bytes // 4  # float32 占 4 bytes
            dummy_tensor = torch.empty((num_elements,), dtype=torch.float32, device='cuda')
            log.info(f"成功抢占 44GB 显存 (tensor size: {num_elements:,} elements)")
            del dummy_tensor
            log.info("已释放抢占的显存对象")
            return
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            log.warning(f"抢占 44GB 失败: {str(e)[:100]}")

            # 尝试抢占 20GB
            try:
                log.info("尝试抢占 20GB GPU 显存...")
                # 计算需要的 tensor 大小：20GB / 4 bytes per float32
                gb_to_bytes = 20 * 1024 * 1024 * 1024  # 20GB in bytes
                num_elements = gb_to_bytes // 4  # float32 占 4 bytes
                dummy_tensor = torch.empty((num_elements,), dtype=torch.float32, device='cuda')
                log.info(f"成功抢占 20GB 显存 (tensor size: {num_elements:,} elements)")
                del dummy_tensor
                log.info("已释放抢占的显存对象")
                return
            except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                log.warning(f"抢占 20GB 失败: {str(e)[:100]}")
                log.warning("显存抢占失败，将继续执行训练流程")
    except Exception as e:
        log.error(f"显存抢占过程出现意外错误: {e}")
        log.warning("将继续执行训练流程")

if __name__ == "__main__":
    
    config_dict, config = load_config("config/rora.yaml")
    logger = get_log(config.output_dir, "setting")

    grab_gpu(logger)


    with open(os.path.join(config.output_dir, "config.yaml"), "w") as file:
        yaml.dump(config_dict, file, default_flow_style=False, sort_keys=False)
    
    ## prepare
    server_name = socket.gethostname()
    logger.info(f"server_name: {server_name}")
    print_dict_paths(config_dict, logger)
    train_config = config.train_config
    test_config = config.test_config
    lora_config = config.lora_config

    lora_config.target_modules = convert_target_modules(lora_config.target_modules)
    set_global_seed(config.seed)
    ft_start_time = datetime.now()
    
    ## model
    model = AutoModelForCausalLM.from_pretrained(config.model, torch_dtype=torch.bfloat16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(config.model)
    tokenizer.pad_token_id = (0)  # unk. we want this to be different from the eos token
    tokenizer.padding_side = "left"  # allow batched inference
    
    ## lora
    peft_config = LoraConfig(
        r=lora_config.rank,
        lora_alpha=lora_config.lora_alpha,
        target_modules=lora_config.target_modules,
        lora_dropout=lora_config.lora_dropout,
        use_dora=getattr(lora_config, "use_dora", False),
    )
    model = get_peft_model(model, peft_config, autocast_adapter_dtype=False)
    
    ## toplora
    if getattr(lora_config, "use_toplora", False):
        replace_toplora_linear(model)
    
    ## kora
    if getattr(lora_config, "use_kora", False):
        replace_kora_linear(model)
    ## krona
    if getattr(lora_config, "use_krona", False):
        krona_cfg = getattr(lora_config, "krona_config", {})
        krona_cfg = krona_cfg.to_dict() if hasattr(krona_cfg, "to_dict") else krona_cfg
        replace_krona_linear(model, config=krona_cfg)
    ## melora
    if getattr(lora_config, "use_melora", False):
        melora_cfg = getattr(lora_config, "melora_config", {})
        melora_cfg = melora_cfg.to_dict() if hasattr(melora_cfg, "to_dict") else melora_cfg
        replace_melora_linear(model, config=melora_cfg)
    ## hira
    if getattr(lora_config, "use_hira", False):
        hira_cfg = getattr(lora_config, "hira_config", {})
        hira_cfg = hira_cfg.to_dict() if hasattr(hira_cfg, "to_dict") else hira_cfg
        replace_hira_linear(model, config=hira_cfg)
    ## rora
    if getattr(lora_config, "use_rora", False):
        replace_rora_linear(model, groups=getattr(lora_config, "rora_groups", 1))

    convert_lora_params_dtype(model, dtype=lora_config.dtype)
    logger.info(model)
    rate = get_trainable_params_numbers(model, path=os.path.join(config.output_dir, "num_params.json"))
    logger.info(rate)

    ## print trainable names
    logger.info("### Trainable Parameters:")
    for name, parameter in model.named_parameters():
        if parameter.requires_grad is True:
            logger.info(f"{name}: {parameter.dtype}")

    ## finetune
    if config.finetune:
        train_data, val_data = get_data(
            config.data_path, 
            train_config.val_set_size, 
            tokenizer, 
            train_config.max_length, 
            train_config.train_on_inputs
            )
        training_args = transformers.TrainingArguments(
            warmup_steps=100,
            save_only_model=True,
            per_device_train_batch_size=train_config.micro_batch_size,
            gradient_accumulation_steps=train_config.batch_size//train_config.micro_batch_size,
            gradient_checkpointing=train_config.use_gradient_checkpointing,
            num_train_epochs=train_config.num_epochs,
            learning_rate=train_config.lr,
            weight_decay=train_config.weight_decay,
            bf16=True,
            logging_steps=10,
            eval_strategy="steps" if train_config.val_set_size > 0 else "no",
            save_strategy="steps",
            eval_steps=train_config.eval_step if train_config.val_set_size > 0 else None,
            save_steps=train_config.save_step,
            output_dir=os.path.join(config.output_dir, "finetuned_result"),
            save_total_limit=1,
            load_best_model_at_end=True if train_config.val_set_size > 0 else False,
            report_to=None,
            seed=config.seed,
            )
        trainer = transformers.Trainer(
                    model=model,
                    train_dataset=train_data,
                    eval_dataset=val_data,
                    args=training_args,
                    data_collator=transformers.DataCollatorForSeq2Seq(
                        tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
                    ),
                )
        
        trainer.train()
        model.save_pretrained(os.path.join(config.output_dir, "finetuned_result"))
        print_delta_time(ft_start_time, logger)

    ## evaluate
    if config.evaluate:
        model.eval()
        if test_config.merge:  # some methods do not support merge
            model = model.merge_and_unload()
        # torch.cuda.empty_cache()
        
        test_datasets = MATH_DATASETS if "math" in config.data_path else COMMONSENSE_DATASETS
        if test_config.test_dataset_ids != "":
            test_datasets = [test_datasets[int(i)] for i in test_config.test_dataset_ids]
        
        set_global_seed(config.seed)
        eval_start_time = datetime.now()
        for test_dataset in test_datasets:
            accuracy = evaluate_dataset(model, tokenizer, test_dataset, test_config.test_batch_size, os.path.join(config.output_dir, "evaluated_result"))
            if accuracy < 0.01:
                logger.info("stop evaluate due to poor accuracy.")
                break
        print_delta_time(eval_start_time, logger)
