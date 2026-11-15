import json
import os
import torch
import torch.distributed as dist
from datetime import datetime
import numpy as np
from collections import OrderedDict

local_rank = int(os.environ.get("RANK", 0))
default_log_level = 2
log_level = {
    0: "DEBUG",
    1: "INFO",
    2: "WARNING",
    3: "ERROR"
}

def Logger(content, level=1, end=''):
    if local_rank == 0 and level >= default_log_level and content != "":
        # 在每个换行符后添加日志级别前缀
        if '\n' in content:
            prefix = f'[{log_level[level]}]'
            lines = content.split('\n')
            formatted_content = '\n'.join([f"{prefix}{line}" if line else line for line in lines])
            print(formatted_content, end=end)
        else:
            print(f'[{log_level[level]}]', content, end=end)

def monitor_multi_gpu_loss_consistency(loss, accumulation_steps, device_type, threshold=0):
    """
    功能：
        多卡训练过程中，检测不同GPU是否出现损失不一致的问题。
    入参:
        loss (torch.Tensor): 当前GPU上计算的损失值
        accumulation_steps (int): 梯度累积的步数，用于缩放损失值
        device_type (str): 计算设备类型，如'cuda:0'
        threshold (float, 可选): 判断损失不一致的阈值，当最大损失与最小损失之差或标准差大于此值时，认为损失不一致
    出参:
        dict:(包含以下键值的字典):
            - loss_mean: 所有GPU上损失值的平均值
            - loss_std: 所有GPU上损失值的标准差
            - loss_min: 所有GPU上最小的损失值
            - loss_max: 所有GPU上最大的损失值
            - losses_inconsistent: 布尔值，表示损失是否不一致
    """
    # 将当前GPU上的损失值转换为张量，并乘以累积步数以获取实际的损失值
    local_loss = torch.tensor([loss.item() * accumulation_steps], device=device_type)
    # 创建一个列表，用于存储所有GPU上的损失值，列表长度为GPU数量
    gathered_losses = [torch.zeros_like(local_loss) for _ in range(dist.get_world_size())]
    # 使用all_gather收集所有GPU上的损失值到gathered_losses列表中
    dist.all_gather(gathered_losses, local_loss)
    # 将张量转换为Python标量值，并存储在all_losses列表中
    all_losses = [tensor.item() for tensor in gathered_losses]
    # 计算所有损失值的平均值
    loss_mean = sum(all_losses) / len(all_losses)
    # 计算损失值的标准差，用于衡量不同GPU间损失的分散程度
    loss_std = torch.std(torch.tensor(all_losses)).item()
    # 获取所有GPU上的最小和最大损失值
    loss_min, loss_max = min(all_losses), max(all_losses)
    # 通过最小和最大损失值的差值和标准差判断损失是否不一致，threshold默认为0
    losses_inconsistent = (loss_max - loss_min > threshold) or (loss_std > threshold)
    # 返回损失统计信息和一致性检查结果
    return {
        "loss_mean": loss_mean, 
        "loss_std": loss_std, 
        "loss_min": loss_min, 
        "loss_max": loss_max, 
        "losses_inconsistent": losses_inconsistent
    }

def compute_grad_norm(model):
    """
    功能：
        计算模型所有参数的梯度L2范数，用于监控训练过程中梯度的变化情况
    入参:
        model (torch.nn.Module): 需要计算梯度范数的模型
    出参:
        float: 所有参数梯度的L2范数值
    """
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return total_norm ** 0.5

def diagnose_grad_norm(grad_norm):
    if grad_norm > 1000:
        return "ERROR", "【全局梯度爆炸】梯度L2范数大于1000! 可能原因: 数值不稳定/参数初始化错误。建议降低学习率或检查模型结构"
    elif grad_norm == 0:
        return "ERROR", "【全局梯度消失】梯度L2范数等于0! 可能原因: 初始化不当/激活函数饱和。建议检查初始化方法或激活函数"
    elif grad_norm > 100:
        return "WARNING", "【全局梯度爆炸风险】梯度L2范数大于100! 可能原因: 学习率过高/未归一化。建议降低学习率或增强梯度裁剪"
    elif grad_norm < 1e-3:
        return "WARNING", "【全局梯度消失风险】梯度L2范数小于0.001! 可能原因: 初始化不当/激活函数饱和。建议检查初始化方法或激活函数"
    else:
        return "DEBUG", f"[全局梯度范数统计]：梯度L2范数为{grad_norm:.6f}，目前处于0.001到100的大致正常区间"

def compute_layer_grad_norms(model):
    """
    功能：
        分析模型各层参数的梯度范数，同时检测梯度中的NaN和Inf值，用于诊断训练过程中的梯度问题。
    入参:
        model (torch.nn.Module): 需要分析梯度的模型
    出参:
        tuple(包含两个元素)：
            - layer_norms (OrderedDict): 各层梯度的L2范数，格式为{layer_name: norm_value}
            - nan_inf_stats (dict): NaN和Inf值的统计信息，包含是否存在异常值、异常层列表和计数
    """
    layer_norms = OrderedDict()  # 存储各层梯度范数的有序字典
    nan_inf_stats = {  # 初始化NaN/Inf统计信息字典
        "has_nan_inf": False,  # 是否存在NaN或Inf值
        "nan_layers": [],      # 包含NaN值的层名称列表
        "inf_layers": [],      # 包含Inf值的层名称列表
        "nan_count": 0,        # NaN值的总数量
        "inf_count": 0,        # Inf值的总数量
        "total_params": 0      # 模型参数总数
    }
    model = model.module if hasattr(model, 'module') else model  # 如果是DDP模型，获取实际模型
    for name, param in model.named_parameters():  # 遍历模型的所有命名参数
        if param.grad is not None:  # 只处理有梯度的参数
            nan_inf_stats["total_params"] += param.numel()  # 累加参数数量
            layer_name = '.'.join(name.split('.')[:2]) if '.' in name else name  # 提取层名称，通常取参数名的前两部分
            # 检查NaN
            if torch.isnan(param.grad).any():  # 检查是否有NaN值
                nan_inf_stats["has_nan_inf"] = True  # 标记存在异常值
                nan_inf_stats["nan_count"] += torch.isnan(param.grad).sum().item()  # 计算NaN值数量
                if layer_name not in nan_inf_stats["nan_layers"]:  # 避免重复添加层名称
                    nan_inf_stats["nan_layers"].append(layer_name)  # 记录包含NaN值的层
            # 检查Inf
            if torch.isinf(param.grad).any():  # 检查是否有Inf值
                nan_inf_stats["has_nan_inf"] = True  # 标记存在异常值
                nan_inf_stats["inf_count"] += torch.isinf(param.grad).sum().item()  # 计算Inf值数量
                if layer_name not in nan_inf_stats["inf_layers"]:  # 避免重复添加层名称
                    nan_inf_stats["inf_layers"].append(layer_name)  # 记录包含Inf值的层
            # 计算有效梯度范数
            valid_grad = param.grad.data.clone()  # 复制梯度数据以进行处理
            if torch.isnan(valid_grad).any() or torch.isinf(valid_grad).any():  # 检查复制的梯度是否包含异常值
                # 当某层梯度为NaN或Inf时，用0替换异常值，但此时计算出的范数并无多大意义，应该先解决梯度异常问题
                valid_grad = torch.where(torch.isnan(valid_grad) | torch.isinf(valid_grad),  # 条件：梯度为NaN或Inf
                                       torch.zeros_like(valid_grad),  # 真值：用0替换异常值
                                       valid_grad)  # 假值：保持原值
            param_norm = valid_grad.norm(2).item()  # 计算有效梯度的L2范数
            layer_norms[layer_name] = layer_norms.get(layer_name, 0) + param_norm ** 2  # 按层累加范数的平方
    # 计算最终范数
    for layer_name in layer_norms:  # 遍历所有层
        layer_norms[layer_name] = layer_norms[layer_name] ** 0.5  # 开平方得到最终L2范数值 
    return layer_norms, nan_inf_stats  # 返回各层梯度范数和NaN/Inf统计信息

def analyze_gradient_problems(layer_norms, nan_inf_stats=None, vanishing_threshold=1e-4, threshold_ratio=100):
    """
    功能：
        根据各层的梯度范数和NaN/Inf统计，分析模型训练中可能存在的梯度问题，如梯度消失、梯度爆炸等。
    入参:
        layer_norms (OrderedDict): 各层梯度的L2范数
        nan_inf_stats (dict, 可选): NaN和Inf值的统计信息
        threshold_ratio (float, 可选): 判断梯度爆炸的比率阈值，默认为100
        vanishing_threshold (float, 可选): 判断梯度消失的阈值，默认为1e-4
    出参:
        dict: 梯度问题分析结果，包含是否存在问题、问题类型、详细信息等
    """
    # 检查NaN/Inf问题
    if nan_inf_stats and nan_inf_stats["has_nan_inf"]:  # 如果存在NaN或Inf值
        # 简单统计NaN和Inf值的数量及百分比
        nan_count = nan_inf_stats["nan_count"]
        inf_count = nan_inf_stats["inf_count"]
        total_params = max(1, nan_inf_stats["total_params"])
        problem_layers = {}
        # 构建简洁的问题描述
        details = "【层间梯度错误】检测到梯度异常值，"
        # NaN统计
        if nan_count > 0:
            nan_percent = 100 * nan_count / total_params
            details += f"NaN值: {nan_count}个({nan_percent:.2f}%)。"
            if nan_inf_stats["nan_layers"]:
                details += f"出现在以下层: {', '.join(nan_inf_stats['nan_layers'])}\n"
                for layer in nan_inf_stats["nan_layers"]:
                    problem_layers[layer] = {"issue": "NaN", "count": nan_count} 
        # Inf统计
        if inf_count > 0:
            inf_percent = 100 * inf_count / total_params
            details += f"Inf值: {inf_count}个({inf_percent:.2f}%)。"
            if nan_inf_stats["inf_layers"]:
                details += f"出现在以下层: {', '.join(nan_inf_stats['inf_layers'])}\n"
                for layer in nan_inf_stats["inf_layers"]:
                    problem_layers[layer] = {"issue": "Inf", "count": inf_count}
        # 返回问题结果
        return {
            "has_problem": True,
            "problem_type": "nan_inf",
            "problem_layers": problem_layers,
            "details": details
        }
    
    if not layer_norms:  # 如果没有层范数数据
        return {  # 返回无问题的默认结果
            "has_problem": True, 
            "problem_type": "normal", 
            "problem_layers": {},  # 空字典而非空列表
            "details": "【层间梯度错误】层间梯度信息为空\n"
        }
    
    # 基本统计量
    norms = list(layer_norms.values())  # 提取所有层的范数值列表
    layer_names = list(layer_norms.keys())  # 提取所有层的名称列表
    min_norm, max_norm = min(norms), max(norms)  # 计算最小和最大范数
    
    # 初始化结果
    result = {  # 创建默认的结果字典
        "has_problem": False, 
        "problem_type": "normal", 
        "problem_layers": {},  # 改为空字典
        "max_ratio": 0, 
        "min_norm": min_norm, 
        "max_norm": max_norm, 
        "early_layers_norm": 0,
        "late_layers_norm": 0,
        "early_late_ratio": 0,
        "details": "梯度正常\n"
    }
    # 检查梯度消失（浅层梯度与深层梯度对比）
    early_layers = norms[:len(norms)//4] if len(norms) >= 4 else norms[:1]  # 取前四分之一的层作为浅层
    late_layers = norms[-len(norms)//4:] if len(norms) >= 4 else norms[-1:]  # 取后四分之一的层作为深层
    
    early_avg = sum(early_layers) / len(early_layers)  # 计算浅层梯度平均值
    late_avg = sum(late_layers) / len(late_layers)  # 计算深层梯度平均值
    # 计算浅层与深层梯度比率
    early_late_ratio = early_avg / late_avg
    # 更新结果中的比率信息
    result["early_layers_norm"] = early_avg
    result["late_layers_norm"] = late_avg
    result["early_late_ratio"] = early_late_ratio
    # 检测梯度问题
    if early_late_ratio < vanishing_threshold:  # 梯度消失：浅层梯度范数 << 深层梯度范数（如 1e-6 vs 1e-2）。
        result["has_problem"] = True
        result["problem_type"] = "gradient_vanishing"
        # 找出梯度激增的层
        problem_layers = {}
        for i in range(1, len(norms)):
            if norms[i] > 0 and norms[i - 1] / norms[i] < vanishing_threshold:
                layer_name = layer_names[i]
                problem_layers[layer_name] = {
                    "norm": norms[i - 1],
                    "next_norm": norms[i],
                    "ratio": norms[i - 1] / norms[i]
                }
        result["problem_layers"] = problem_layers
        result["details"] = f"【层间梯度消失】浅层梯度平均值({early_avg:.2e})远小于深层梯度平均值({late_avg:.2e})，比率为{early_late_ratio:.2e}\n"
        if problem_layers:
            result["details"] += f"【层间梯度消失】层间梯度激增(上一层 << 下一层)发生在以下层: {', '.join(problem_layers.keys())}\n"
    
    elif early_late_ratio > threshold_ratio:  # 梯度爆炸：浅层梯度范数 >> 深层梯度范数（如 1e3 vs 1e-1）。
        result["has_problem"] = True
        result["problem_type"] = "gradient_exploding"
        # 找出梯度激增的层
        problem_layers = {}
        for i in range(1, len(norms)):
            if norms[i] > 0 and norms[i - 1] / norms[i] > threshold_ratio:
                layer_name = layer_names[i]
                problem_layers[layer_name] = {
                    "prev_norm": norms[i - 1],
                    "norm": norms[i],
                    "ratio": norms[i - 1] / norms[i]
                }
        result["problem_layers"] = problem_layers
        result["details"] = f"【层间梯度爆炸】浅层梯度平均值({early_avg:.2e})远大于深层梯度平均值({late_avg:.2e})，比率为{early_late_ratio:.2e}\n"
        if problem_layers:
            result["details"] += f"【层间梯度爆炸】层间梯度骤减(上一层 >> 下一层)发生在以下层: {', '.join(problem_layers.keys())}\n"

    # 若之前无错误，检查各层梯度范数是否在同一数量级
    if not result["has_problem"] and max_norm / (min_norm + 1e-10) > threshold_ratio:
        # 找出梯度最小和最大的层
        min_norm_layer = layer_names[norms.index(min_norm)]
        max_norm_layer = layer_names[norms.index(max_norm)]
        result["has_problem"] = True
        result["problem_type"] = "gradient_imbalance"
        result["details"] = f"【层间梯度失衡】层间梯度范数差异过大，最小为{min_norm_layer}层({min_norm:.2e})，最大为{max_norm_layer}层({max_norm:.2e})，相差{(max_norm // min_norm)}倍，超过{threshold_ratio}倍\n"

    return result  # 返回最终分析结果

def register_expert_usage_hooks(model):
    """注册钩子函数，收集MoE专家的使用情况"""
    hooks = []  # 存储所有注册的钩子函数引用，便于后续管理
    base_model = model.module if hasattr(model, 'module') else model  # 如果是DDP模型则获取.module，否则直接使用原模型
    moe_info = {}  # 用于存储每个gate模块对应的专家数量
    
    # 定义钩子函数
    def gate_forward_hook(module, input, output):  # Gate前向传播的钩子函数，用于统计专家使用情况
        _, indices = output  # 从gate输出中获取专家索引（指示每个token被路由到哪些专家）
        n_routed_experts = moe_info.get(id(module))  # 获取当前gate对应的专家数量
        # 初始化或更新专家使用计数
        if not hasattr(module, '_expert_use_counts'):  # 如果模块还没有专家使用计数属性
            module._expert_use_counts = torch.zeros(n_routed_experts, dtype=torch.long, device=indices.device)  # 创建计数张量
        # 统计专家使用情况
        flat_indices = indices.flatten()  # 将二维索引张量展平为一维，每个token选取的专家索引
        unique_experts, expert_counts = torch.unique(flat_indices, return_counts=True)  # 统计每个专家被激活的次数
        for expert_idx, count in zip(unique_experts.tolist(), expert_counts.tolist()):  # 遍历每个专家及其激活次数
            module._expert_use_counts[expert_idx] += count  # 累加该专家的使用计数
    
    # 为每个MoE层的Gate注册钩子
    if hasattr(base_model, 'layers'):  # 检查模型是否有layers属性
        for i, layer in enumerate(base_model.layers):  # 遍历模型的所有层
            if hasattr(layer, 'ffn') and hasattr(layer.ffn, 'gate'):  # 检查层是否包含MoE结构（ffn.gate）
                moe_layer = layer.ffn  # 获取MoE层（在deepseek模型中为ffn）
                gate = moe_layer.gate  # 获取路由门控机制（gate）
                if hasattr(moe_layer, 'n_routed_experts'):  # 检查MoE层是否定义了专家数量
                    moe_info[id(gate)] = moe_layer.n_routed_experts  # 记录gate模块ID与专家数量的映射关系
                    hook = gate.register_forward_hook(gate_forward_hook)  # 为gate注册前向钩子函数
                    hooks.append(hook)  # 保存钩子引用，以防需要后续移除
                else:
                    Logger(f"警告: Layer {i} 的MoE层没有n_routed_experts属性")
        Logger(f'【MOE专家统计】模型共{len(hooks)}个专家层，每层{moe_layer.n_routed_experts}个专家模块，均已注册钩子函数，用于统计专家激活情况\n')

def collect_expert_usage(model):
    """收集模型中MoE层专家的使用情况，按照指定的数据结构格式"""
    model = model.module if hasattr(model, 'module') else model  # 处理分布式模型，获取实际模型对象
    # 初始化MoE统计信息，按moe_stats.log要求的格式
    expert_stats = {
        "total_expert_count": 0,          # 全局专家总数
        "total_token_count": 0,           # 全局处理token总数
        "layers": {}                       # 各层详细信息
    }
    # 遍历模型中的所有MoE层
    if hasattr(model, 'layers'):
        for i, layer in enumerate(model.layers):
            if hasattr(layer, 'ffn') and hasattr(layer.ffn, 'gate') and hasattr(layer.ffn, 'n_routed_experts'):
                layer_name = f"layer_{i}"
                moe_layer = layer.ffn
                gate = moe_layer.gate
                n_routed_experts = moe_layer.n_routed_experts
                # 累加全局专家数量
                expert_stats["total_expert_count"] += n_routed_experts
                # 初始化当前层的统计信息
                expert_stats["layers"][layer_name] = {
                    "layer_expert_count": n_routed_experts,  # 层专家数量
                    "layer_token_count": 0,                  # 层处理token总数
                }
                # 收集专家使用计数
                if hasattr(gate, '_expert_use_counts'):
                    expert_counts = gate._expert_use_counts.detach().cpu().numpy()
                    # 为每个专家记录token处理数
                    layer_token_count = 0
                    for j in range(n_routed_experts):
                        expert_id = f"expert_{j}"
                        count = int(expert_counts[j]) if j < len(expert_counts) else 0
                        expert_stats["layers"][layer_name][expert_id] = count
                        layer_token_count += count
                    # 更新层token数和全局token数
                    expert_stats["layers"][layer_name]["layer_token_count"] = layer_token_count
                    expert_stats["total_token_count"] += layer_token_count
    return expert_stats

def analyze_expert_usage(expert_stats, threshold_low=0.03, threshold_high=0.5, threshold_cv=0.5, threshold_gini=0.25):
    """
    分析专家使用情况，计算负载均衡指标，检测异常情况
    入参:
        expert_stats (dict): 专家使用统计信息，由collect_expert_usage函数收集
        threshold_low (float): 判断专家使用率低的阈值，默认为3%
        threshold_high (float): 判断专家使用率高的阈值，默认为50%
        threshold_cv (float): 判断CV系数过高的阈值，默认为0.5
        threshold_gini (float): 判断Gini系数过高的阈值，默认为0.25
    出参:
        dict: 分析结果，包含各种均衡性指标和异常情况报告
    """

    def calculate_gini(values):
        """
        计算Gini系数，衡量分布不均衡程度
        入参:
            values (list): 数值列表
        出参:
            float: Gini系数，0表示完全均衡，1表示完全不均衡
        """
        # 处理空列表或全零列表
        if not values or all(v == 0 for v in values):
            return 0.0
        
        # 按升序排序
        sorted_values = sorted(values)
        n = len(sorted_values)
        cumsum = np.cumsum(sorted_values)  # 计算累积和数组
        
        # 计算洛伦兹曲线下面积与完全平等线下面积的比值
        return (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n if cumsum[-1] > 0 else 0.0

    # 检查是否有专家统计数据
    if "total_expert_count" not in expert_stats or expert_stats["total_expert_count"] == 0:
        # 如果没有专家数据或专家总数为0，返回无问题的结果
        return {
            "has_problem": False, 
            "problem_type": "no_data", 
            "details": "没有收集到专家使用数据"
        }
    
    # 初始化返回结果结构
    result = {
        "has_problem": False,  # 初始化为无问题
        "problem_type": "",    # 问题类型初始化为空
        "details": "专家使用正常",  # 默认详情信息
        "metrics": {  # 指标分析结果
            "global": {},  # 全局指标
            "layers": {}   # 每层指标
        },
        "anomalies": {  # 异常情况
            "global": {},  # 全局异常
            "layers": {}   # 每层异常
        }
    }
    
    # 提取全局指标数据
    total_token_count = expert_stats["total_token_count"]  # 总token数
    total_expert_count = expert_stats["total_expert_count"]  # 总专家数
    
    # 准备全局专家使用率数据
    expert_global_counts = {}  # 创建字典存储每个专家的全局token计数
    for layer_name, layer_data in expert_stats["layers"].items():  # 遍历每一层
        for key, value in layer_data.items():  # 遍历层内每个键值对
            if key.startswith("expert_") and not key.endswith("count"):  # 筛选专家使用数据，命名查找注意兼容性
                expert_id = f"{layer_name}_{key}"  # 创建全局唯一的专家ID
                expert_global_counts[expert_id] = value  # 记录该专家处理的token数
    
    # 计算全局专家选择率，即每个专家处理的token占总token的比例
    global_usage_rates = {}
    for expert_id, count in expert_global_counts.items():
        global_usage_rates[expert_id] = count / total_token_count  # 计算使用率
    
    # 计算全局Gini系数 - 衡量专家使用率的不均衡程度
    global_gini = calculate_gini(list(expert_global_counts.values()))
    
    # 计算全局CV系数 (变异系数) - 标准差与均值的比，衡量数据的离散程度
    global_usage_values = np.array(list(expert_global_counts.values()))  # 转换为numpy数组
    # 计算变异系数，避免均值为0时的除零错误
    global_cv = np.std(global_usage_values) / np.mean(global_usage_values) if np.mean(global_usage_values) > 0 else 0
    
    # 计算全局期望使用率
    global_expected_rate = 1.0 / total_expert_count  # 理想情况下每个专家的平均使用率
    
    # 存储全局指标到结果字典
    result["metrics"]["global"] = {
        "gini": global_gini,  # Gini系数
        "cv": global_cv,      # 变异系数
        "usage_rates": global_usage_rates,  # 每个专家的使用率
        "mean_usage": np.mean(global_usage_values) / total_token_count if total_token_count > 0 else 0,  # 平均使用率
        "std_usage": np.std(global_usage_values) / total_token_count if total_token_count > 0 else 0,     # 使用率标准差
        "expected_rate": global_expected_rate,  # 期望平均使用率
        "thresholds": {  # 告警阈值
            "low": threshold_low * global_expected_rate,  # 低使用率阈值
            "high": (1 + threshold_high) * global_expected_rate,  # 高使用率阈值
            "cv": threshold_cv,  # CV系数阈值
            "gini": threshold_gini  # Gini系数阈值
        }
    }
    
    # 检测全局高负载专家 - 处理的token比例显著高于平均值
    high_load_experts = []
    for expert_id, rate in global_usage_rates.items():
        # 如果专家使用率高于预期平均值的(1+threshold_high)倍，视为高负载
        if rate > global_expected_rate * (1 + threshold_high):
            high_load_experts.append((expert_id, rate))  # 记录高负载专家ID和其使用率
    
    # 检测全局冷启动专家 - 使用率显著低于平均值的专家
    cold_start_experts = []
    for expert_id, rate in global_usage_rates.items():
        # 如果专家使用率低于预期平均值的threshold_low倍，视为冷启动专家
        if rate < global_expected_rate * threshold_low:
            cold_start_experts.append((expert_id, rate))  # 记录冷启动专家ID和其使用率
    
    # 记录全局异常情况，如果有高负载专家、冷启动专家、CV值超标或Gini系数超标
    if high_load_experts or cold_start_experts or global_cv > threshold_cv or global_gini > threshold_gini:
        result["has_problem"] = True  # 标记存在问题
        result["anomalies"]["global"] = {
            "high_load_experts": sorted(high_load_experts, key=lambda x: x[1], reverse=True),  # 按使用率降序排列高负载专家
            "cold_start_experts": sorted(cold_start_experts, key=lambda x: x[1]),             # 按使用率升序排列冷启动专家
            "cv_threshold_exceeded": True if global_cv > threshold_cv else False,  # CV值是否超过阈值
            "gini_threshold_exceeded": True if global_gini > threshold_gini else False,  # Gini系数是否超过阈值
            "gini": global_gini,  # 记录全局Gini系数
            "expected_rate": global_expected_rate,  # 期望平均使用率
            "thresholds": {  # 告警阈值
                "low": threshold_low * global_expected_rate,  # 低使用率阈值
                "high": (1 + threshold_high) * global_expected_rate,  # 高使用率阈值
                "cv": threshold_cv,  # CV系数阈值
                "gini": threshold_gini  # Gini系数阈值
            }
        }
        # 设置问题类型和详情信息
        if len(cold_start_experts) > 0:
            # 冷启动专家问题优先报告
            result["problem_type"] = "cold_start_experts"
            cold_start_pct = len(cold_start_experts) / total_expert_count * 100  # 计算冷启动专家占比
            result["details"] = f"全局冷启动专家：检测到{len(cold_start_experts)}个专家({cold_start_pct:.1f}%)使用率过低，全局CV={global_cv:.4f}，全局Gini={global_gini:.4f}"
        elif len(high_load_experts) > 0:
            # 其次报告高负载专家问题
            result["problem_type"] = "high_load_experts"
            high_load_pct = len(high_load_experts) / total_expert_count * 100  # 计算高负载专家占比
            result["details"] = f"全局高负载专家：检测到{len(high_load_experts)}个专家({high_load_pct:.1f}%)负载过高，全局CV={global_cv:.4f}，全局Gini={global_gini:.4f}"
        elif global_cv > threshold_cv:
            # 报告全局CV值超标问题
            result["problem_type"] = "high_global_cv"
            result["details"] = f"全局负载不均：全局CV={global_cv:.4f}，全局Gini={global_gini:.4f}，全局CV超过阈值{threshold_cv}"
        elif global_gini > threshold_gini:
            # 报告全局Gini系数超标问题
            result["problem_type"] = "high_global_gini"
            result["details"] = f"全局负载不均：全局Gini={global_gini:.4f}，全局CV={global_cv:.4f}，全局Gini超过阈值{threshold_gini}"
    
    # 获取默认层的专家数量和期望使用率
    if expert_stats["layers"]:
        first_layer_name = next(iter(expert_stats["layers"]))
        default_layer_expert_count = expert_stats["layers"][first_layer_name].get("layer_expert_count", 0)
        default_layer_expected_rate = 1.0 / default_layer_expert_count if default_layer_expert_count > 0 else 0
        # 在层级添加共享的expected_rate和thresholds
        result["metrics"]["layers"]["expected_rate"] = default_layer_expected_rate
        result["metrics"]["layers"]["thresholds"] = {
            "low": threshold_low * default_layer_expected_rate,
            "high": (1 + threshold_high) * default_layer_expected_rate,
            "cv": threshold_cv,
            "gini": threshold_gini
        }
        # 在异常信息中也添加共享的expected_rate和thresholds
        result["anomalies"]["layers"]["expected_rate"] = default_layer_expected_rate
        result["anomalies"]["layers"]["thresholds"] = {
            "low": threshold_low * default_layer_expected_rate,
            "high": (1 + threshold_high) * default_layer_expected_rate,
            "cv": threshold_cv,
            "gini": threshold_gini
        }
    
    # 分析每一层的专家使用情况
    for layer_name, layer_data in expert_stats["layers"].items():
        # 提取当前层的统计数据
        layer_token_count = layer_data["layer_token_count"]  # 当前层处理的token总数
        layer_expert_count = layer_data["layer_expert_count"]  # 当前层的专家数量
        
        # 收集层内专家使用数据
        expert_counts = {}
        for key, value in layer_data.items():
            # 筛选专家使用数据，排除layer_token_count和layer_expert_count等统计字段
            if key.startswith("expert_") and not key.endswith("count"):
                expert_counts[key] = value  # 存储专家ID和其处理的token数
        
        # 跳过没有专家数据的层
        if not expert_counts:
            continue

        # 计算层内期望使用率
        layer_expected_rate = 1.0 / layer_expert_count  # 层内理想平均使用率
        
        # 如果是第一层，将期望使用率和阈值添加到layers层级
        if "expected_rate" not in result["metrics"]["layers"]:
            result["metrics"]["layers"]["expected_rate"] = layer_expected_rate
            result["metrics"]["layers"]["thresholds"] = {
                "low": threshold_low * layer_expected_rate,
                "high": (1 + threshold_high) * layer_expected_rate,
                "cv": threshold_cv,
                "gini": threshold_gini
            }
            
            # 在异常信息中也添加期望使用率和阈值
            result["anomalies"]["layers"]["expected_rate"] = layer_expected_rate
            result["anomalies"]["layers"]["thresholds"] = {
                "low": threshold_low * layer_expected_rate,
                "high": (1 + threshold_high) * layer_expected_rate,
                "cv": threshold_cv,
                "gini": threshold_gini
            }
        
        # 计算每个专家在层内的选择率
        layer_usage_rates = {}
        for expert_id, count in expert_counts.items():
            # 计算专家在当前层的使用率，避免除零错误
            layer_usage_rates[expert_id] = count / layer_token_count if layer_token_count > 0 else 0
        
        # 计算层内Gini系数
        layer_gini = calculate_gini(list(expert_counts.values()))
        
        # 计算层内CV系数
        layer_usage_values = np.array(list(expert_counts.values()))  # 转换为numpy数组
        # 计算变异系数，避免均值为0时的除零错误
        layer_cv = np.std(layer_usage_values) / np.mean(layer_usage_values) if np.mean(layer_usage_values) > 0 else 0
        
        # 记录层内指标
        result["metrics"]["layers"][layer_name] = {
            "gini": layer_gini,  # 层内Gini系数
            "cv": layer_cv,      # 层内变异系数
            "usage_rates": layer_usage_rates,  # 层内每个专家的使用率
            "mean_usage": np.mean(layer_usage_values) / layer_token_count if layer_token_count > 0 else 0,  # 层内平均使用率
            "std_usage": np.std(layer_usage_values) / layer_token_count if layer_token_count > 0 else 0,     # 层内使用率标准差
            "expert_count": layer_expert_count  # 记录专家数量
        }
        
        # 检测层内高负载专家
        layer_high_load = []
        for expert_id, rate in layer_usage_rates.items():
            # 如果专家使用率高于层内预期平均值的(1+threshold_high)倍，视为高负载
            if rate > layer_expected_rate * (1 + threshold_high):
                layer_high_load.append((expert_id, rate))  # 记录高负载专家ID和其使用率
        
        # 检测层内冷启动专家
        layer_cold_start = []
        for expert_id, rate in layer_usage_rates.items():
            # 如果专家使用率低于层内预期平均值的threshold_low倍，视为冷启动专家
            if rate < layer_expected_rate * threshold_low:
                layer_cold_start.append((expert_id, rate))  # 记录冷启动专家ID和其使用率
        
        # 记录层内异常情况
        if layer_high_load or layer_cold_start or layer_cv > threshold_cv:
            if "layers" not in result["anomalies"]:
                result["anomalies"]["layers"] = {}  # 确保layers字典已初始化
            
            result["has_problem"] = True  # 标记存在问题
            result["anomalies"]["layers"][layer_name] = {
                "high_load_experts": sorted(layer_high_load, key=lambda x: x[1], reverse=True),  # 按使用率降序排列高负载专家
                "cold_start_experts": sorted(layer_cold_start, key=lambda x: x[1]),             # 按使用率升序排列冷启动专家
                "cv_threshold_exceeded": True if layer_cv > threshold_cv else False,  # CV值是否超过阈值
                "gini": layer_gini,  # 记录层内Gini系数
                "expert_count": layer_expert_count  # 记录专家数量
            }
            
            # 如果全局没有设置问题类型，从层问题设置（优先级低于全局问题）
            if not result["problem_type"] and (layer_cold_start or layer_high_load or layer_cv > threshold_cv):
                if layer_cold_start:
                    # 冷启动专家问题优先报告
                    result["problem_type"] = "layer_cold_start_experts"
                    cold_start_pct = len(layer_cold_start) / layer_expert_count * 100  # 计算冷启动专家占比
                    result["details"] = f"层内冷启动专家：{layer_name}层检测到{len(layer_cold_start)}个专家({cold_start_pct:.1f}%)使用率过低，层内CV={layer_cv:.4f}，Gini={layer_gini:.4f}"
                elif layer_high_load:
                    # 其次报告高负载专家问题
                    result["problem_type"] = "layer_high_load_experts"
                    high_load_pct = len(layer_high_load) / layer_expert_count * 100  # 计算高负载专家占比
                    result["details"] = f"层内高负载专家：{layer_name}层检测到{len(layer_high_load)}个专家({high_load_pct:.1f}%)负载过高，层内CV={layer_cv:.4f}，Gini={layer_gini:.4f}"
                elif layer_cv > threshold_cv:
                    # 最后报告层内CV值超标问题
                    result["problem_type"] = "high_layer_cv"
                    result["details"] = f"层内负载不均：{layer_name}层CV={layer_cv:.4f}，Gini={layer_gini:.4f}，超过阈值{threshold_cv}"
    
    # 将usage_rates转换为百分比格式，保留4位小数，其他保留10位小数
    for layer_name, layer_data in result["metrics"]["layers"].items():
        if layer_name == "expected_rate" or layer_name == "thresholds":
            continue 
        # 转换层级usage_rates为百分比
        for expert_id, rate in layer_data["usage_rates"].items():
            layer_data["usage_rates"][expert_id] = f"{rate * 100:.4f}%"
        # 保留mean_usage和std_usage为10位小数
        layer_data["mean_usage"] = f"{layer_data['mean_usage']:.10f}"
        layer_data["std_usage"] = f"{layer_data['std_usage']:.10f}"
        # 保留gini和cv为10位小数
        layer_data["gini"] = f"{layer_data['gini']:.10f}"
        layer_data["cv"] = f"{layer_data['cv']:.10f}"
    
    # 转换全局usage_rates为百分比
    for expert_id, rate in result["metrics"]["global"]["usage_rates"].items():
        result["metrics"]["global"]["usage_rates"][expert_id] = f"{rate * 100:.4f}%"
    # 保留全局mean_usage和std_usage为10位小数
    result["metrics"]["global"]["mean_usage"] = f"{result['metrics']['global']['mean_usage']:.10f}"
    result["metrics"]["global"]["std_usage"] = f"{result['metrics']['global']['std_usage']:.10f}"
    # 保留全局gini和cv为10位小数
    result["metrics"]["global"]["gini"] = f"{result['metrics']['global']['gini']:.10f}"
    result["metrics"]["global"]["cv"] = f"{result['metrics']['global']['cv']:.10f}"
    # 格式化全局expected_rate和阈值
    result["metrics"]["global"]["expected_rate"] = f"{result['metrics']['global']['expected_rate']:.10f}"
    result["metrics"]["global"]["thresholds"]["low"] = f"{result['metrics']['global']['thresholds']['low']:.10f}"
    result["metrics"]["global"]["thresholds"]["high"] = f"{result['metrics']['global']['thresholds']['high']:.10f}"
    result["metrics"]["global"]["thresholds"]["cv"] = f"{result['metrics']['global']['thresholds']['cv']:.10f}"
    result["metrics"]["global"]["thresholds"]["gini"] = f"{result['metrics']['global']['thresholds']['gini']:.10f}"
    # 格式化层级共享的expected_rate和阈值
    if "expected_rate" in result["metrics"]["layers"]:
        result["metrics"]["layers"]["expected_rate"] = f"{result['metrics']['layers']['expected_rate']:.10f}"
        result["metrics"]["layers"]["thresholds"]["low"] = f"{result['metrics']['layers']['thresholds']['low']:.10f}"
        result["metrics"]["layers"]["thresholds"]["high"] = f"{result['metrics']['layers']['thresholds']['high']:.10f}"
        result["metrics"]["layers"]["thresholds"]["cv"] = f"{result['metrics']['layers']['thresholds']['cv']:.10f}"
        result["metrics"]["layers"]["thresholds"]["gini"] = f"{result['metrics']['layers']['thresholds']['gini']:.10f}"
    if "expected_rate" in result["anomalies"]["layers"]:
        result["anomalies"]["layers"]["expected_rate"] = f"{result['anomalies']['layers']['expected_rate']:.10f}"
        result["anomalies"]["layers"]["thresholds"]["low"] = f"{result['anomalies']['layers']['thresholds']['low']:.10f}"
        result["anomalies"]["layers"]["thresholds"]["high"] = f"{result['anomalies']['layers']['thresholds']['high']:.10f}"
        result["anomalies"]["layers"]["thresholds"]["cv"] = f"{result['anomalies']['layers']['thresholds']['cv']:.10f}"
        result["anomalies"]["layers"]["thresholds"]["gini"] = f"{result['anomalies']['layers']['thresholds']['gini']:.10f}"
    
    # 将异常情况中的high_load_experts和cold_start_experts的小数保留10位
    if "anomalies" in result and "layers" in result["anomalies"]:
        for layer_name, layer_anomalies in result["anomalies"]["layers"].items():
            if layer_name == "expected_rate" or layer_name == "thresholds":
                continue
            # 处理high_load_experts，保留10位小数
            if "high_load_experts" in layer_anomalies and layer_anomalies["high_load_experts"]:
                formatted_high_load = []
                for expert_name, rate in layer_anomalies["high_load_experts"]:
                    formatted_high_load.append([expert_name, f"{rate:.10f}"])
                layer_anomalies["high_load_experts"] = formatted_high_load
            # 处理cold_start_experts，保留10位小数
            if "cold_start_experts" in layer_anomalies and layer_anomalies["cold_start_experts"]:
                formatted_cold_start = []
                for expert_name, rate in layer_anomalies["cold_start_experts"]:
                    formatted_cold_start.append([expert_name, f"{rate:.10f}"])
                layer_anomalies["cold_start_experts"] = formatted_cold_start
            # 格式化gini值
            if "gini" in layer_anomalies:
                layer_anomalies["gini"] = f"{layer_anomalies['gini']:.10f}"
    
    # 处理全局异常情况中的high_load_experts和cold_start_experts
    if "anomalies" in result and "global" in result["anomalies"]:
        global_anomalies = result["anomalies"]["global"]
        # 处理全局high_load_experts，保留10位小数
        if "high_load_experts" in global_anomalies and global_anomalies["high_load_experts"]:
            formatted_high_load = []
            for expert_name, rate in global_anomalies["high_load_experts"]:
                formatted_high_load.append([expert_name, f"{rate:.10f}"])
            global_anomalies["high_load_experts"] = formatted_high_load
        # 处理全局cold_start_experts，保留10位小数
        if "cold_start_experts" in global_anomalies and global_anomalies["cold_start_experts"]:
            formatted_cold_start = []
            for expert_name, rate in global_anomalies["cold_start_experts"]:
                formatted_cold_start.append([expert_name, f"{rate:.10f}"])
            global_anomalies["cold_start_experts"] = formatted_cold_start
        # 格式化expected_rate和阈值
        if "expected_rate" in global_anomalies:
            global_anomalies["expected_rate"] = f"{global_anomalies['expected_rate']:.10f}"
        if "thresholds" in global_anomalies:
            global_anomalies["thresholds"]["low"] = f"{global_anomalies['thresholds']['low']:.10f}"
            global_anomalies["thresholds"]["high"] = f"{global_anomalies['thresholds']['high']:.10f}"
            global_anomalies["thresholds"]["cv"] = f"{global_anomalies['thresholds']['cv']:.10f}"
            global_anomalies["thresholds"]["gini"] = f"{global_anomalies['thresholds']['gini']:.10f}"
 
    # 打印层级异常情况(仅打印前3个异常层)
    if "layers" in result["anomalies"] and result["anomalies"]["layers"]:
        # 按CV系数排序层，找出最不均衡的3层
        sorted_layers = sorted(
            [(layer_name, anomalies) for layer_name, anomalies in result["anomalies"]["layers"].items()
             if layer_name != "expected_rate" and layer_name != "thresholds"],
            key=lambda x: x[1].get("cv", 0) if isinstance(x[1], dict) else 0,
            reverse=True
        )[:3]
    
    return result  # 返回最终分析结果

def log_training_info(loss, args, grad_norm=None, model=None, wandb=None):
    global default_log_level
    default_log_level = args.log_level
    log_error = ""
    log_warning = ""
    log_info = ""
    log_debug = ""

    """ 1. 监控多卡损失一致性 """
    loss_stats = None
    if args.ddp:
        loss_stats = monitor_multi_gpu_loss_consistency(
            loss=loss, accumulation_steps=args.accumulation_steps, device_type=args.device_type
        )
        if loss_stats["losses_inconsistent"]:
            log_error += f"【多卡损失异常】平均值:{loss_stats['loss_mean']:.6f}, "
            log_error += f"最大值:{loss_stats['loss_max']:.6f}, 最小值:{loss_stats['loss_min']:.6f}, "
            log_error += f"标准差:{loss_stats['loss_std']:.6f}\n"
        else:
            log_debug += f"[多卡损失一致]:平均值:{loss_stats['loss_mean']:.6f}, "
            log_debug += f"最大值:{loss_stats['loss_max']:.6f}, 最小值:{loss_stats['loss_min']:.6f}, "
            log_debug += f"标准差:{loss_stats['loss_std']:.6f}\n"

    """ 2. 梯度范数监控与分析 """
    layer_grad_analysis = None
    nan_inf_stats = None
    if grad_norm is not None:
        """ 2.1 全局梯度范数异常检测 """
        if torch.isnan(torch.tensor(grad_norm)):
            log_error += f'【全局梯度计算错误】梯度范数为NaN，梯度可能计算错误\n'
        elif torch.isinf(torch.tensor(grad_norm)):
            log_error += f'【全局梯度爆炸】梯度范数为Inf，梯度可能爆炸\n'
        else:
            alert_level, alert_message = diagnose_grad_norm(grad_norm)
            if alert_level == "ERROR":
                log_error += f'{alert_message}\n'
            elif alert_level == "WARNING":
                log_warning += f'{alert_message}\n'
            elif alert_level == "INFO":
                log_info += f'{alert_message}\n'
            else:
                log_debug += f'{alert_message}\n'
        """ 2.2 层间梯度范数异常检测 """
        # 计算每层梯度范数和NaN/Inf统计
        layer_norms, nan_inf_stats = compute_layer_grad_norms(model)
        # 分析梯度问题
        layer_grad_analysis = analyze_gradient_problems(layer_norms, nan_inf_stats)
        # 如果检测到梯度问题，添加到日志
        if layer_grad_analysis["has_problem"]:
            log_error += f"{layer_grad_analysis['details']}"
            # 如果存在问题层且不是NaN/Inf问题，直接输出问题层信息
            if layer_grad_analysis["problem_layers"] and layer_grad_analysis["problem_type"] != "nan_inf":
                log_error += f"问题层信息: {layer_grad_analysis['problem_layers']}"
        else:
            log_debug += f"[层间梯度范数统计]：浅层(前1/4)梯度范数为{layer_grad_analysis['early_layers_norm']:.6f}, 深层(后1/4)梯度范数为{layer_grad_analysis['late_layers_norm']:.6f}, "
            log_debug += f"浅层/深层梯度范数比为{layer_grad_analysis['early_late_ratio']:.6f}, "
            log_debug += f"层间最小梯度范数为{layer_grad_analysis['min_norm']:.6f}, 层间最大梯度范数为{layer_grad_analysis['max_norm']:.6f}, 层间最大/最小梯度范数比为{(layer_grad_analysis['max_norm'] // layer_grad_analysis['min_norm'])}\n"
    """ 3. MoE专家使用率监控 """
    expert_usage_analysis = None
    expert_stats = None
    # 收集专家使用情况
    expert_stats = collect_expert_usage(model)
    with open('./logs/moe_stats.log', 'w', encoding='utf-8') as f:
        json.dump(expert_stats, f, ensure_ascii=False, indent=4)
    # 分析专家使用问题
    expert_usage_analysis = analyze_expert_usage(expert_stats)
    with open('./logs/moe_stats_analysis.log', 'w', encoding='utf-8') as f:
        json.dump(expert_usage_analysis, f, ensure_ascii=False, indent=4)

    # 如果检测到专家使用问题，添加到日志
    if "global" in expert_usage_analysis["metrics"]:
        global_metrics = expert_usage_analysis["metrics"]["global"]
        global_anomalies = expert_usage_analysis["anomalies"].get("global", {})
        # 获取专家总数
        total_expert_count = expert_stats.get("total_expert_count", 0)
        # 高负载专家统计
        high_load_experts = global_anomalies.get("high_load_experts", [])
        high_load_count = len(high_load_experts)
        high_load_pct = high_load_count / total_expert_count * 100 if total_expert_count > 0 else 0
        # 冷启动专家统计
        cold_start_experts = global_anomalies.get("cold_start_experts", [])
        cold_start_count = len(cold_start_experts)
        cold_start_pct = cold_start_count / total_expert_count * 100 if total_expert_count > 0 else 0
        # 全局平衡指标
        gini = global_metrics.get("gini", "0")
        cv = global_metrics.get("cv", "0")
        # 阈值信息
        thresholds = global_metrics.get("thresholds", {})
        low_threshold = thresholds.get("low", "0")
        high_threshold = thresholds.get("high", "0")
        cv_threshold = thresholds.get("cv", "0")
        gini_threshold = thresholds.get("gini", "0")
    if expert_usage_analysis["has_problem"]:
            # 格式化输出
            log_warning += f"【MOE专家全局统计告警】:\n"
            log_warning += f"  高负载专家: {high_load_count}个 ({high_load_pct:.1f}%)\n"
            log_warning += f"  冷启动专家: {cold_start_count}个 ({cold_start_pct:.1f}%)\n"
            log_warning += f"  全局GINI系数: {gini}, CV系数: {cv}\n"
            log_warning += f"  阈值配置: 低负载阈值={low_threshold}, 高负载阈值={high_threshold}, CV阈值={cv_threshold}, Gini阈值={gini_threshold}\n"
    else:
        # 格式化输出
            log_debug += f"[MOE专家全局统计]:\n"
            log_debug += f"  高负载专家: {high_load_count}个 ({high_load_pct:.1f}%)\n"
            log_debug += f"  冷启动专家: {cold_start_count}个 ({cold_start_pct:.1f}%)\n"
            log_debug += f"  全局GINI系数: {gini}, CV系数: {cv}\n"
            log_debug += f"  阈值配置: 低负载阈值={low_threshold}, 高负载阈值={high_threshold}, CV阈值={cv_threshold}, Gini阈值={gini_threshold}\n"
    
    """4. 输出日志"""
    Logger(log_error, 3)
    Logger(log_warning, 2)
    Logger(log_info, 1)
    Logger(log_debug, 0)

    """5. wandb日志记录"""
    # 记录全局梯度范数
    # 记录全局CV、全局Gini、全局专家高负载率、全局专家冷启动率