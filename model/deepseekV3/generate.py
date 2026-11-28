import os
import json
from argparse import ArgumentParser
from re import M
from typing import List

import torch
import torch.distributed as dist
from transformers import AutoTokenizer
from safetensors.torch import load_model

# from model.deepseekV3.model import Transformer, ModelArgs
from model import Transformer, ModelArgs # 推理时这句


# 用于远程调试代码，在本地启动debugpy
# import debugpy
# debug_port = 5679
# debugpy.listen(('0.0.0.0', debug_port))
# print(f"port={debug_port}，等待调试器连接")
# debugpy.wait_for_client()
# print(f"调试器已连接")

def sample(logits, temperature: float = 1.0):
    """
    Samples a token from the logits using temperature scaling.

    Args:
        logits (torch.Tensor): The logits tensor for token predictions.
        temperature (float, optional): Temperature for scaling logits. Defaults to 1.0.

    Returns:
        torch.Tensor: The sampled token.
    """
    logits = logits / max(temperature, 1e-5)
    probs = torch.softmax(logits, dim=-1)
    return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)


@torch.inference_mode()
def generate(
    model: Transformer,
    prompt_tokens: List[List[int]],
    max_new_tokens: int,
    eos_id: int,
    temperature: float = 1.0
) -> List[List[int]]:
    """
    Generates new tokens based on the given prompt tokens using the specified model.

    Args:
        model (Transformer): The transformer model used for token generation.
        prompt_tokens (List[List[int]]): A list of lists containing the prompt tokens for each sequence.
        max_new_tokens (int): The maximum number of new tokens to generate.
        eos_id (int): The end-of-sequence token ID.
        temperature (float, optional): The temperature value for sampling. Defaults to 1.0.

    Returns:
        List[List[int]]: A list of lists containing the generated tokens for each sequence.
    """
    # 计算每个提示序列+问题的长度
    prompt_lens = [len(t) for t in prompt_tokens]
    # 确保长度不超过模型的最大序列长度限制
    assert max(prompt_lens) <= model.max_seq_len, f"Prompt length exceeds model maximum sequence length (max_seq_len={model.max_seq_len})"
    # 计算总序列长度，取模型最大长度和(提示长度+新生成token数)的较小值
    # 注意这里的max_seq_len并不是预训练时候的句长，那个是original_seq_len
    # 是否可以理解为是模型设置的外推上限？推理时临时传入的最大句长不能超过外推上限
    total_len = min(model.max_seq_len, max_new_tokens + max(prompt_lens))
    # 创建一个用于存储所有序列token的张量，初始值为-1
    tokens = torch.full((len(prompt_tokens), total_len), -1, dtype=torch.long, device="cuda")
    # 将输入的提示token复制到tokens张量中
    for i, t in enumerate(prompt_tokens):
        tokens[i, :len(t)] = torch.tensor(t, dtype=torch.long, device="cuda")
    # 初始化上一个位置的指针
    prev_pos = 0
    # 创建一个布尔张量，标记哪些序列已完成生成（初始全为False）
    finished = torch.tensor([False] * len(prompt_tokens), device="cuda")
    # 创建一个掩码，标记哪些位置已填入提示tokens
    prompt_mask = tokens != -1
    # 从最短提示长度开始，逐位置自回归生成token
    for cur_pos in range(min(prompt_lens), total_len):
        # 模型前向传播，获取logits输出（只处理从prev_pos到cur_pos的token）
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.forward(tokens[:, prev_pos:cur_pos], prev_pos)
        # 根据温度参数决定生成策略
        if temperature > 0:
            # 温度大于0时使用采样方法
            next_token = sample(logits, temperature)
        else:
            # 温度为0时使用贪心解码，选择概率最高的token
            next_token = logits.argmax(dim=-1)
        # 如果当前位置已有提示token，保留原token；否则使用新生成的token
        next_token = torch.where(prompt_mask[:, cur_pos], tokens[:, cur_pos], next_token)
        # 将选择的token存储到对应位置
        tokens[:, cur_pos] = next_token
        # 更新完成标记：对于非提示部分，检查是否生成了结束符
        finished |= torch.logical_and(~prompt_mask[:, cur_pos], next_token == eos_id)
        # 更新前一个位置指针
        prev_pos = cur_pos
        # 如果所有序列都已完成生成，则提前结束循环
        if finished.all():
            break
    # 准备返回结果
    completion_tokens = []
    # 处理每个序列的生成结果
    for i, toks in enumerate(tokens.tolist()):
        # 只保留提示后面生成的新token，且不超过max_new_tokens
        toks = toks[prompt_lens[i]:prompt_lens[i]+max_new_tokens]
        # 如果序列中包含结束符，在结束符处截断
        if eos_id in toks:
            toks = toks[:toks.index(eos_id)]
        # 将处理后的生成序列添加到结果列表
        completion_tokens.append(toks)
    
    # 返回所有序列的生成结果
    return completion_tokens


def main(
    ckpt_path: str,
    config: str,
    input_file: str = "",
    interactive: bool = True,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
) -> None:
    """
    Main function to load the model and perform interactive or batch text generation.

    Args:
        ckpt_path (str): Path to the model checkpoint directory.
        config (str): Path to the model configuration file.
        input_file (str, optional): Path to a file containing input prompts. Defaults to "".
        interactive (bool, optional): Whether to run in interactive mode. Defaults to True.
        max_new_tokens (int, optional): Maximum number of new tokens to generate. Defaults to 100.
        temperature (float, optional): Temperature for sampling. Defaults to 1.0.
    """
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group("nccl")
    global print
    if rank != 0:
        print = lambda *_, **__: None
    torch.cuda.set_device(local_rank)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(8)
    torch.manual_seed(965)
    with open(config) as f:
        args = ModelArgs(**json.load(f))
    # print(args)
    with torch.device("cuda"):
        model = Transformer(args)
        model.eval()
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
    # print("使用的聊天模板:", tokenizer.chat_template)
    # tokenizer.decode(generate(model, [tokenizer.encode("DeepSeek")], 2, -1, 1.)[0])
    # 加载模型权重并转换数据类型
    from safetensors.torch import load_file
    state_dict = load_file(os.path.join(ckpt_path, f"model{rank}-mp{world_size}.safetensors"), device="cuda")
    
    # 转换权重数据类型为bfloat16以匹配推理时的期望格式
    for key in state_dict:
        if state_dict[key].dtype == torch.float32:
            state_dict[key] = state_dict[key].to(torch.bfloat16)
    
    model.load_state_dict(state_dict, strict=False)

    if interactive:
        messages = []
        while True:
            
            total_length = sum(len(item["content"]) for item in messages)
            # print("上一次对话结束时的上下文长度：" + str(total_length + 100))

            if total_length + 100 >= model.max_seq_len:
                messages = []
                print("长度超过%d，清空上下文" % model.max_seq_len)                   
            if world_size == 1:
                prompt = input(">>> ")
            elif rank == 0:
                prompt = input(">>> ")
                objects = [prompt]
                dist.broadcast_object_list(objects, 0)
            else:
                objects = [None]
                dist.broadcast_object_list(objects, 0)
                prompt = objects[0]
            if prompt == "/exit":
                break
            elif prompt == "/clear":
                messages.clear()
                continue
            messages.append({"role": "user", "content": prompt})
            prompt_tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)
            # print("输入的messages:", messages)
            # print("应用模板后的raw tokens:", prompt_tokens)
            # print("解码后的完整输入:", tokenizer.decode(prompt_tokens))
            completion_tokens = generate(model, [prompt_tokens], max_new_tokens, tokenizer.eos_token_id, temperature)
            completion = tokenizer.decode(completion_tokens[0], skip_special_tokens=True)
            print("回答:", completion)
            messages.append({"role": "assistant", "content": completion})
    else:
        with open(input_file) as f:
            prompts = [line.strip() for line in f.readlines()]
        assert len(prompts) <= args.max_batch_size, f"Number of prompts exceeds maximum batch size ({args.max_batch_size})"
        prompt_tokens = [tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True) for prompt in prompts]
        if len(prompt_tokens) > 0:
            print("批处理模式下第一个例子的token:", prompt_tokens[0])
            print("解码后的输入:", tokenizer.decode(prompt_tokens[0]))
        completion_tokens = generate(model, prompt_tokens, max_new_tokens, tokenizer.eos_token_id, temperature)
        completions = tokenizer.batch_decode(completion_tokens, skip_special_tokens=True)
        for prompt, completion in zip(prompts, completions):
            print("Prompt:", prompt)
            print("Completion:", completion)
            print()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    """
    Command-line interface for distributed text generation.

    Arguments:
        --ckpt-path (str): Path to the model checkpoint directory.
        --config (str): Path to the model configuration file.
        --input-file (str, optional): File containing prompts for batch processing.
        --interactive (bool, optional): Enable interactive mode for generating text.
        --max-new-tokens (int, optional): Maximum number of new tokens to generate. Defaults to 200.
        --temperature (float, optional): Temperature for sampling. Defaults to 0.2.

    Raises:
        AssertionError: If neither input-file nor interactive mode is specified.
    """
    parser = ArgumentParser()
    parser.add_argument("--ckpt-path", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--input-file", type=str, default="")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()
    assert args.input_file or args.interactive, "Either input-file or interactive mode must be specified"
    main(args.ckpt_path, args.config, args.input_file, args.interactive, args.max_new_tokens, args.temperature)
