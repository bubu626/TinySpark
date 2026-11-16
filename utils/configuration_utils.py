import os

# !/usr/bin/env python
# -*-编码: UTF-8 -*-
import torch
import argparse

def getArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TS-Deepseek-V3 Pretraining")
    """Deepseek-V3 模型参数集，help中是原始开源代码的默认值"""
    # 单卡训练超参
    parser.add_argument("--max_batch_size", type=int, default=32, help="max_batch_size=8")
    parser.add_argument("--original_seq_len", type=int, default=512, help="original_seq_len=4096")
    parser.add_argument("--max_seq_len", type=int, default=4096, help="max_seq_len=4096 * 4")
    parser.add_argument("--dtype", type=str, default="bf16", help="dtype=bf16")
    parser.add_argument("--vocab_size", type=int, default=6400, help="vocab_size=102400")
    parser.add_argument("--dim", type=int, default=768, help="dim=2048")
    parser.add_argument("--inter_dim", type=int, default=3072, help="inter_dim=10944")
    parser.add_argument("--moe_inter_dim", type=int, default=1408, help="moe_inter_dim=1408")
    parser.add_argument("--n_layers", type=int, default=12, help="n_layers=27")
    # n_dense_layers等于n_layers相当于没有moe，超小模型可能不适合使用moe
    parser.add_argument("--n_dense_layers", type=int, default=12, help="n_dense_layers=1")
    parser.add_argument("--n_heads", type=int, default=12, help="n_heads=16")
    parser.add_argument("--n_routed_experts", type=int, default=8, help="n_routed_experts=64")
    parser.add_argument("--n_shared_experts", type=int, default=1, help="n_shared_experts=2")
    parser.add_argument("--n_activated_experts", type=int, default=2, help="n_activated_experts=6")

    parser.add_argument("--n_expert_groups", type=int, default=1, help="n_expert_groups=1")
    parser.add_argument("--n_limited_groups", type=int, default=1, help="n_limited_groups=1")
    parser.add_argument("--score_func", type=str, default="softmax", help="score_func=softmax")
    parser.add_argument("--route_scale", type=float, default=1., help="route_scale=1.")
    parser.add_argument("--q_lora_rank", type=int, default=0, help="q_lora_rank=0")
    parser.add_argument("--kv_lora_rank", type=int, default=512, help="kv_lora_rank=512")
    parser.add_argument("--qk_nope_head_dim", type=int, default=64, help="qk_nope_head_dim=128")
    parser.add_argument("--qk_rope_head_dim", type=int, default=32, help="qk_rope_head_dim=64")
    parser.add_argument("--v_head_dim", type=int, default=64, help="v_head_dim=128")
    parser.add_argument("--rope_theta", type=float, default=10000.0, help="rope_theta=10000.0")
    parser.add_argument("--rope_factor", type=float, default=8, help="rope_factor=40")
    parser.add_argument("--beta_fast", type=int, default=16, help="beta_fast=32")
    parser.add_argument("--beta_slow", type=int, default=1, help="beta_slow=1")
    parser.add_argument("--mscale", type=float, default=1., help="mscale=1.")

    # # 多卡训练超参
    # parser.add_argument("--max_batch_size", type=int, default=32, help="max_batch_size=8")
    # parser.add_argument("--max_seq_len", type=int, default=512, help="max_seq_len=4096 * 4")
    # parser.add_argument("--dtype", type=str, default="bf16", help="dtype=bf16")
    # parser.add_argument("--vocab_size", type=int, default=6400, help="vocab_size=102400")
    # parser.add_argument("--dim", type=int, default=512, help="dim=2048")
    # parser.add_argument("--inter_dim", type=int, default=2048, help="inter_dim=10944")
    # parser.add_argument("--moe_inter_dim", type=int, default=1408, help="moe_inter_dim=1408")
    # parser.add_argument("--n_layers", type=int, default=12, help="n_layers=27")
    # parser.add_argument("--n_dense_layers", type=int, default=1, help="n_dense_layers=1")
    # parser.add_argument("--n_heads", type=int, default=8, help="n_heads=16")
    # parser.add_argument("--n_routed_experts", type=int, default=8, help="n_routed_experts=64")
    # parser.add_argument("--n_shared_experts", type=int, default=3, help="n_shared_experts=2")
    # parser.add_argument("--n_activated_experts", type=int, default=1, help="n_activated_experts=6")

    # parser.add_argument("--n_expert_groups", type=int, default=1, help="n_expert_groups=1")
    # parser.add_argument("--n_limited_groups", type=int, default=1, help="n_limited_groups=1")
    # parser.add_argument("--score_func", type=str, default="softmax", help="score_func=softmax")
    # parser.add_argument("--route_scale", type=float, default=1., help="route_scale=1.")
    # parser.add_argument("--q_lora_rank", type=int, default=0, help="q_lora_rank=0")
    # parser.add_argument("--kv_lora_rank", type=int, default=128, help="kv_lora_rank=512")
    # parser.add_argument("--qk_nope_head_dim", type=int, default=64, help="qk_nope_head_dim=128")
    # parser.add_argument("--qk_rope_head_dim", type=int, default=32, help="qk_rope_head_dim=64")
    # parser.add_argument("--v_head_dim", type=int, default=64, help="v_head_dim=128")
    # parser.add_argument("--original_seq_len", type=int, default=512, help="original_seq_len=4096")
    # parser.add_argument("--rope_theta", type=float, default=10000.0, help="rope_theta=10000.0")
    # parser.add_argument("--rope_factor", type=float, default=40, help="rope_factor=40")
    # parser.add_argument("--beta_fast", type=int, default=32, help="beta_fast=32")
    # parser.add_argument("--beta_slow", type=int, default=1, help="beta_slow=1")
    # parser.add_argument("--mscale", type=float, default=1., help="mscale=1.")

    """预训练参数集"""
    parser.add_argument("--attn_impl", type=str, default="naive", help="naive:预训练;absorb:推理")
    parser.add_argument("--use_wandb", action="store_true", help="Use Weights & Biases")
    parser.add_argument("--wandb_project", type=str, default="TinySpark-SFT", help="Weights & Biases project name")
    parser.add_argument("--data_path", type=str, default="./datasets/pretrain_t2t.jsonl", help="Path to training data")
    parser.add_argument("--ddp", action="store_true", help="Use DistributedDataParallel")
    parser.add_argument("--accumulation_steps", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold")
    parser.add_argument("--output_dir", type=str, default="./outputs/pretrain/", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--base_lr", type=float, default=1e-3, help="Learning rate")
    # 训练调度
    parser.add_argument("--warmup_steps", type=int, default=2000, help="线性 warmup 步数；若为 0 则按比例自动设置")
    parser.add_argument("--min_lr_ratio", type=float, default=0.1, help="最小学习率占 base_lr 的比例，用于余弦退火下限")
    parser.add_argument("--device_type", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu",
                        help="Device to use")
    parser.add_argument("--model_path", type=str, default="../../output/1.CFSLM-T4-dsv3_20250322.pth", help="Model checkpoint directory")
    parser.add_argument("--inference_max_seq_len", type=int, default=1024, help="推理时的最大序列长度")
    parser.add_argument("--save_checkpoint_times", type=int, default=20480, help="Save checkpoint times")

    # 权重监视器
    parser.add_argument("--use_monitor", action="store_true", help="是否在训练过程中监测模型梯度等信息")
    # 增加参数多少个step做一次监视器数据统计
    parser.add_argument("--monitor_step", type=int, default=None, help="监视器采样频率，默认等于save_checkpoint_times")
    # 日志级别还保留，给想开监视器但是不想debug日志的场景使用
    parser.add_argument("--log_level", type=int, default=1, help="日志级别")
    """QA评估参数集"""
    parser.add_argument("--evaluate_qa", action="store_true", help="是否在训练过程中评估问答能力")
    parser.add_argument("--qa_questions_file", type=str, default="./sample_questions.json", help="评估问题文件路径，如果为None则使用默认问题")
    """sft参数集"""
    parser.add_argument("--sft_switch", action="store_true", help="是否开启sft训练")
    parser.add_argument("--sft_model_path", type=str, default="./outputs/pretrain/20261115/TinySpark_pretrain_epoch3_step44159.pt", help="预训练模型路径")
    parser.add_argument("--sft_data_path", type=str, default="./datasets/sft_t2t.jsonl", help="Path to training data")
    # parser.add_argument("--sft_data_path", type=str, default="./datasets/test/quick_sft_512.jsonl", help="Path to training data")
    parser.add_argument("--sft_epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--sft_learning_rate", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--sft_accumulation_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--sft_output_dir", type=str, default="./outputs/sft/", help="Output directory")
    

    args = parser.parse_args()
    
    # 如果monitor_step为None，则设置为save_checkpoint_times的两倍
    if args.monitor_step is None:
        args.monitor_step = args.save_checkpoint_times
        
    return args

def mergeArgs(modelConfig, args):
    r"""
    为了简便和灵活，并未强制声明入参类型；首次实现此函数时预期的入参类型分别为：
    modelConfig: PretrainedConfig
    args:        argparse.Namespace
    如果你传入了自定义的配置文件或者命令行参数集，你可能需要调整代码，来保证正确合并模型默认参数和命令行传入的参数
    """
    for key in modelConfig.__dict__.keys():
        if hasattr(args, key):
            setattr(modelConfig, key, getattr(args, key))
    return modelConfig

def update_log_id(suffix):
    # 构建文件路径
    file_path = f"log_id_{suffix}.txt"

    # 如果文件不存在，则创建文件并初始化 log_id 为 0
    if not os.path.exists(file_path):
        with open(file_path, "w") as f:
            f.write("0")
        log_id = 0
    else:
        # 读取文件中的 log_id
        with open(file_path, "r") as f:
            log_id = int(f.read().strip())

    # 自增 log_id
    log_id += 1
    with open(file_path, 'w+') as file:
        file.truncate(0)
    # 将自增后的 log_id 写回文件
    with open(file_path, "w") as f:
        f.write(str(log_id))

    return log_id

def read_pth(model_path: str):
    model_data = torch.load(model_path)
    print(model_data.keys())

if __name__ == '__main__':
    read_pth('')
