import os
import debugpy

local_rank = int(os.environ.get("RANK", 0))
# 用于远程调试代码，在本地启动debugpy
# debug_port = 5678 + local_rank
# debugpy.listen(('0.0.0.0', debug_port))
# print(f"进程{local_rank}， port={debug_port}，等待调试器连接")
# debugpy.wait_for_client()
# print(f"调试器{local_rank}已连接")

import math
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch import optim
# from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, DistributedSampler
# from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoTokenizer
import random
import time
from datetime import datetime
import shutil

from utils.configuration_utils import getArgs, mergeArgs, update_log_id
from datasets.datasets import LMDataset, SFTDataset
from model.deepseekV3.model import Transformer as DeepSeekV3
from model.deepseekV3.model import ModelArgs
from model.deepseekV3.monitor import log_training_info, compute_grad_norm, register_expert_usage_hooks
# from model.deepseekV3.evaluation import evaluate_qa

"""debug张量时使用。控制tensor的打印精度，设置为math.inf表示打印所有的tensor元素"""
# torch.set_printoptions(threshold=math.inf)

# 日志级别约定
log_level = {
    0: "DEBUG",
    1: "INFO",
    2: "WARNING",
    3: "ERROR"
}
default_log_level = 1

def Logger(content, level=1, end='\n'):
    # if local_rank == 0 and level >= default_log_level and content != "":
    #     if '\n' in content: # 在每个换行符后添加日志级别前缀
    #         prefix = f'[{log_level[level]}]'
    #         lines = content.split('\n')
    #         formatted_content = '\n'.join([f"{prefix}{line}" if line else line for line in lines])
    #         print(formatted_content, end=end)
    #     else:
    #         print(f'[{log_level[level]}]', content, end=end)
    if local_rank != 0 or level < default_log_level or not content:
        return
    prefix = f'[{log_level[level]}]'
    lines = content.split('\n')
    formatted = '\n'.join(f'{prefix}{line}' if line else '' for line in lines)
    print(formatted, end=end)

def get_lr(current_step, total_steps, lr):
    """带最小学习率的余弦衰减学习率调度公式，通过余弦函数控制学习率从初始值lr平滑衰减至0.1lr"""
    return lr*(0.1 + 0.45*(1 + math.cos(math.pi * current_step / total_steps)))

def CustomCrossEntropyLoss(logits, targets, inputs_mask):
    """
    :param logits: 模型输出的 logits，维度为 (max_batch_size, seq_len, vocab_size)，包含了每个位置的每个词的预测
    :param targets: 原始入参文本，维度为 (max_batch_size, seq_len)
    :param inputs_mask: 输入的 mask，维度为 (max_batch_size, seq_len)
    :return: 计算得到的损失
    """
    logits = logits.contiguous().view(-1, logits.size(-1))
    targets = targets.contiguous().view(-1)
    inputs_mask = inputs_mask.contiguous().view(-1)

    # reduction='none'，因为还需要手动进行 mask 操作
    loss_fn = torch.nn.CrossEntropyLoss(reduction='none')
    loss = loss_fn(logits, targets)
    loss = loss * inputs_mask
    loss = loss.sum() / inputs_mask.sum()
    return loss

def train_epoch(model, dataloader, optimizer, epoch, args, iter_per_epoch):
    model.train()
    last_step_time = time.time()
    for step, (inputs, targets, inputs_mask) in enumerate(dataloader):
        inputs = inputs.to(args.device_type) if torch.cuda.is_available() else inputs # 将inputs移动到GPU
        targets = targets.to(args.device_type) if torch.cuda.is_available() else targets # 将targets移动到GPU
        inputs_mask = inputs_mask.to(args.device_type) if torch.cuda.is_available() else inputs_mask # 将inputs_mask移动到GPU

        lr = get_lr(
            epoch * iter_per_epoch + step,
            args.epochs * iter_per_epoch,
            args.base_lr
        )
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with ctx: # 自动混合精度训练上下文
            logits = model(inputs) # 前向传播，计算输出
            loss = criterion(logits, targets, inputs_mask) # 计算损失
            loss = loss / args.accumulation_steps # 损失累积
            # 梯度消失有可能是样本中夹杂了特殊字符，是否中断要自行评估
            # if torch.isnan(loss) or torch.isinf(loss):
            #     Logger(f"【严重错误】第{step+1}步的loss出现异常值: {loss}", level=3)
            #     exit(0)
        # # 在loss.backward()前添加同步点
        # if args.ddp:
        #     torch.cuda.synchronize()
        #     dist.barrier()
        
        scaler.scale(loss).backward() # 反向传播，计算梯度
        
        if args.use_monitor and (step + 1) % args.monitor_step == 0:
            grad_norm = compute_grad_norm(model) # 计算梯度范数
            # 使用monitor.py中的函数记录训练信息
            log_training_info(
                loss=loss,
                args=args,
                grad_norm=grad_norm,
                model=model,  # 传入模型实例用于分层梯度分析
                wandb=wandb if 'wandb' in globals() else None
            )
            # 保存moe_stats.log和moe_stats_analysis.log到output_dir目录下
            moe_stats_path = os.path.join('./moe_stats.log')
            moe_stats_analysis_path = os.path.join('./moe_stats_analysis.log')
            shutil.copy(moe_stats_path, os.path.join(args.output_dir, f'moe_stats_step{step + 1}.log'))
            shutil.copy(moe_stats_analysis_path, os.path.join(args.output_dir, f'moe_stats_analysis_step{step + 1}.log'))
            
        if (step + 1) % args.accumulation_steps == 0:
            if torch.isnan(loss) or torch.isinf(loss): # 检测到NaN loss，跳过此步
                Logger(f"检测到NaN loss，跳过此步")
                optimizer.zero_grad(set_to_none=True)
                continue
            else:
                scaler.unscale_(optimizer) # 取消梯度缩放
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip) # 梯度裁剪
                scaler.step(optimizer)
                scaler.update() # 更新梯度缩放器
                optimizer.zero_grad(set_to_none=True)
                # scheduler.step() # 使用了自定义的get_lr方法就不需要引入调度器

        if step == 0 or (step + 1) % args.accumulation_steps == 0: # 每积累args.accumulation_steps步打印一次日志
            current_time = time.time()
            step_time = current_time - last_step_time
            last_step_time = current_time
            Logger(
                '{} Epoch:[{}/{}], Step({}s):{}[{}/{}], lr:{:.12f}, Loss:{:.8f}'.format(
                    time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()),
                    epoch + 1,
                    args.epochs,
                    int(step_time),
                    (step + 1) // args.accumulation_steps,
                    (step + 1) if step > 0 else 0, # iter_per_epoch已经除以了batch_size
                    iter_per_epoch,
                    optimizer.param_groups[-1]['lr'],
                    loss.item() * args.accumulation_steps
                ),
                level=1
            )
            log_dict = {
                "loss": loss.item() * args.accumulation_steps,
                "lr": optimizer.param_groups[-1]['lr'],
            }
            # 添加wandb存在性检查，只有主进程且wandb已初始化时记录
            if wandb is not None and (not args.ddp or local_rank == 0):
                wandb.log(log_dict)

        if ((step + 1) % args.save_checkpoint_times == 0) or (epoch == args.epochs - 1 and step + 1 == iter_per_epoch):
            if args.ddp:
                dist.barrier()
            if args.sft_switch:
                checkpoint_name = f"checkpoint_sft_epoch{epoch + 1}_step{step + 1}"
            else:
                checkpoint_name = f"checkpoint_pretrain_epoch{epoch + 1}_step{step + 1}"
            if args.ddp:
                checkpoint_name += f"_rank{local_rank}"
            if epoch == args.epochs - 1 and step + 1 == iter_per_epoch: # 最后一个step
                checkpoint_name = checkpoint_name.replace("checkpoint", "TinySpark", 1)
            model_checkpoint = os.path.join(args.output_dir, f"{checkpoint_name}.pt")
            state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            # 转换权重数据类型为bfloat16以匹配推理时的期望格式
            for key in state_dict:
                if state_dict[key].dtype == torch.float32:
                    state_dict[key] = state_dict[key].to(torch.bfloat16)

            torch.save(state_dict, model_checkpoint)
            
            # evaluate_qa(model, step + 1, args, local_rank, tokenizer)
            
            # 🔧 评测后再次检查内存，确认内存已释放
            # try:
            #     import psutil
            #     mem = psutil.virtual_memory()
            #     total_mem_gb = mem.total / (1024 ** 3)
            #     available_mem_gb = mem.available / (1024 ** 3)
            #     mem_percent = mem.percent
            #     Logger(f"[评测后-系统资源] 内存: 总计 {total_mem_gb:.2f}GB, 可用 {available_mem_gb:.2f}GB, 占用比例 {mem_percent:.2f}%", level=1)
            # except Exception as e:
            #     Logger(f"[评测后-系统资源] 获取失败: {e}", level=1)

if __name__ == "__main__":
    args = getArgs() # 超参
    modelConfig = ModelArgs() # Deepseek-V3 模型规模参数
    default_log_level = args.log_level # 美化日志打印
    if args.ddp: # 多卡
        dist.init_process_group(backend="nccl") # NCCL = NVIDIA Collective Communications Library，英伟达显卡专用分布式通信后端
        args.device_type = f"cuda:{local_rank}" # 标记当前进程对应的 GPU
        # local_rank 是当前进程在本机上的 GPU 编号，在脚本头部获取，由环境变量得到

    # 不同 GPU 使用不同的固化种子
    # 权重随机初始化
    seed = 42 + local_rank
    random.seed(seed) # Python 原生随机模块
    torch.manual_seed(seed) # PyTorch CPU 随机种子
    torch.cuda.manual_seed(seed) # 当前 GPU 随机种子

    # 复用了MiniMind的Tokenizer，方便后续做对照
    tokenizer = AutoTokenizer.from_pretrained('./model/tokenizer') # 加载Tokenizer(与MiniMind保持一致)
    args.vocab_size = tokenizer.vocab_size # 更新实际词表大小
    modelConfig = mergeArgs(modelConfig, args) # 合并模型参数和工程参数
    model = DeepSeekV3(modelConfig) # 创建Deepseek-V3模型

    # 微调模式
    if args.sft_switch:
        args.output_dir = args.sft_output_dir
        args.accumulation_steps = args.sft_accumulation_steps
        args.epochs = args.sft_epochs
        args.base_lr = args.sft_learning_rate
        state_dict = torch.load(args.sft_model_path, map_location=args.device_type)
        try:
            model.load_state_dict(state_dict, strict=True)
        except Exception as e:
            Logger(f"严格加载失败: {e}")
            Logger("尝试使用strict=False加载")
            model.load_state_dict(state_dict, strict=False)
    # 每次自动按时间戳创建输出目录
    args.output_dir = os.path.join(args.output_dir, time.strftime("%Y%m%d-%H%M%S", time.localtime()))
    os.makedirs(args.output_dir, exist_ok=True)

    torch.cuda.set_device(args.device_type)
    device = torch.device(args.device_type)
    model.to(device)
    if args.ddp:
        # ddp模式下模型的词嵌入和输出头是不能同步的，因为进行了词表拆分，每个GPU分配的词表不同，同步就会导致覆盖。
        model._ddp_params_and_buffers_to_ignore = {
            "embed.weight",
            "head.weight"
        }
        model = DistributedDataParallel(model, 
            device_ids=[local_rank], 
            output_device=local_rank
            )
    if args.sft_switch: # 微调
        data_ds = SFTDataset(args.sft_data_path, tokenizer, args.max_seq_len)
    else: # 预训练或推理
        data_ds = LMDataset(args.data_path, tokenizer, args.max_seq_len)
    train_sampler = DistributedSampler(data_ds) if args.ddp else None # 这句在分布式没跑过
    dataloader = DataLoader(
        data_ds,
        batch_size=args.max_batch_size,
        pin_memory=True,
        drop_last=True,  # 防止最后一批次不足
        shuffle=False,
        persistent_workers=False  # 防止内存累积
    )
    iter_per_epoch = len(dataloader)
    # 当 warmup_steps <= 0 时，按总步数的 2% 自动设置 warmup 步数
    total_steps = max(1, args.epochs * iter_per_epoch)
    if getattr(args, 'warmup_steps', 0) <= 0:
        args.warmup_steps = max(1, int(0.02 * total_steps))
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype in ['float16', 'bfloat16'])) # 梯度缩放器
    # 优化器和调度器保持和Minimind一致，方便比对效果
    optimizer = optim.AdamW(model.parameters(), lr=args.base_lr)
    # 损失是CrossEntropyLoss，自定义函数仅细化了损失计算过程
    criterion = CustomCrossEntropyLoss
    ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True) # 自动混合精度训练上下文
    wandb = None
    if args.use_wandb and (not args.ddp or local_rank == 0): # 初始化wandb，仅主进程记录
        log_id = update_log_id(args.wandb_project)
        import wandb
        args.wandb_run_name =f'{log_id}.{args.wandb_project}-Epoch{args.epochs}|Batch{args.max_batch_size}|Lr{args.base_lr}|loss{args.accumulation_steps}step_{datetime.now().strftime("%Y%m%d")}.{datetime.now().strftime("%H%M%S")}'
        wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(modelConfig))
    Logger(f'【模型总参数量】：{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f} 百万', level=1)
    Logger("【模型参数】：", level=1)
    for key, value in vars(modelConfig).items():
        Logger(f"{key}: {value}")
    if args.use_monitor:
        register_expert_usage_hooks(model)

    # 开始训练
    mode = "SFT" if args.sft_switch else "预训练"
    Logger(f"【{mode}开始】：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}", level=1)
    for epoch in range(args.epochs):
        train_epoch(model, dataloader, optimizer, epoch, args, iter_per_epoch)
    Logger(f"【{mode}结束】：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}", level=1)