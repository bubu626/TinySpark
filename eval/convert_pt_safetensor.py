import torch
from safetensors.torch import save_file
import argparse
import os
import traceback
import sys

# 固定的根目录
MODEL_ROOT_DIR = "/home/projects/TinySpark/outputs/"
OUTPUT_ROOT_DIR = "/home/projects/TinySpark/eval/deepseek-v3"

def convert_model(model_name, rank=0, world_size=1):
    """
    将PyTorch模型(.pt/.pth)转换为safetensors格式
    
    Args:
        model_name (str): 模型文件名
        rank (int): 当前处理的rank编号
        world_size (int): 总的进程数
    """
    try:
        # 构建完整的模型路径
        model_path = os.path.join(MODEL_ROOT_DIR, model_name)
        if not os.path.exists(model_path):
            print(f"错误：模型文件 {model_path} 不存在")
            return False
        
        # 确保输出目录存在
        os.makedirs(OUTPUT_ROOT_DIR, exist_ok=True)
        
        # 加载PyTorch模型权重
        print(f"正在加载模型: {model_path}")
        state_dict = torch.load(model_path, map_location="cpu")
        
        # 如果加载的是整个模型对象而不是state_dict，需要提取state_dict
        if hasattr(state_dict, "state_dict"):
            state_dict = state_dict.state_dict()
        
        # 过滤掉不支持的类型（如complex64）
        filtered_state_dict = {}
        skipped_keys = []
        
        for key, tensor in state_dict.items():
            # 跳过复数类型的张量
            if tensor.dtype == torch.complex64 or tensor.dtype == torch.complex128:
                skipped_keys.append(key)
                continue
            # 转换float32为bfloat16以匹配推理时的期望格式
            if tensor.dtype == torch.float32:
                tensor = tensor.to(torch.bfloat16)
            filtered_state_dict[key] = tensor
        
        if skipped_keys:
            print(f"警告：由于类型不支持，跳过了以下键: {skipped_keys}")
        
        # 保存为safetensors格式
        output_path = os.path.join(OUTPUT_ROOT_DIR, f"model{rank}-mp{world_size}.safetensors")
        print(f"状态字典包含 {len(filtered_state_dict)} 个键")
        
        save_file(filtered_state_dict, output_path)
        print(f"模型已转换并保存到: {output_path}")
        return True
            
    except Exception as e:
        print(f"发生错误: {e}")
        traceback.print_exc()
        return False

def main():
    parser = argparse.ArgumentParser(description="将PyTorch模型转换为safetensors格式")
    parser.add_argument("model_name", type=str, help="模型文件名称")
    parser.add_argument("--rank", type=int, default=0, help="当前进程的rank编号")
    parser.add_argument("--world_size", type=int, default=1, help="总进程数")
    
    args = parser.parse_args()
    success = convert_model(args.model_name, args.rank, args.world_size)
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main()
