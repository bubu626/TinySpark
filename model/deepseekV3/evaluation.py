import json
import time
import torch
import os
from tabulate import tabulate
from datetime import datetime
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
from transformers import AutoTokenizer

from model.deepseekV3.generate import generate 

def Logger(content, end='\n'):
    """
    分布式环境中的日志打印函数，只在主进程打印
    
    Args:
        content: 要打印的内容
        end: 行尾字符
    """
    if dist.is_initialized():
        if dist.get_rank() == 0:
            print(content, end=end, flush=True)
    else:
        print(content, end=end, flush=True)

def evaluate_qa(model, step, args, ddp_local_rank=0, tokenizer=None):
    """
    使用问答任务评估模型性能
    
    Args:
        model: 已加载的模型实例（可以是Transformer或DistributedDataParallel包装的模型）
        step: 当前训练步数
        args: 训练参数
        ddp_local_rank: 当前进程的rank
        tokenizer: 分词器实例，如果为None则重新加载
        
    Returns:
        None
    """
    Logger("=====================================================================================================")
    if not args.ddp:
        Logger(f"未在分布式环境中运行，将使用单卡模式实时评测")
    
    # 使用传入的模型，只需切换到eval模式
    eval_model = model
    eval_device = f"cuda:{ddp_local_rank}" if torch.cuda.is_available() else "cpu"
    
    try:
        # 切换模型到评测模式，但不重新加载权重
        eval_model.eval()

        # 如果没有传入tokenizer，则加载
        if tokenizer is None:
            eval_tokenizer = AutoTokenizer.from_pretrained('./model/tokenizer', model_max_length=args.max_seq_len)
        else:
            eval_tokenizer = tokenizer
        
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        Logger(f"评测第 {step} 个step，开始评估模型")
        questions_file = args.qa_questions_file
        with open(questions_file, 'r', encoding='utf-8') as f:
            qa_data = json.load(f)
        log_file = os.path.join(args.output_dir, f"eval_qa_step_{step}.log")
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(f"模型评估 - 步骤: {step}\n")
            f.write(f"评估时间: {current_time}\n")
        total_tokens = 0
        total_time = 0
        results = []
        max_tokens = args.inference_max_seq_len
        all_category_data = qa_data["questions"]
        local_results = []
        for category_data in all_category_data:
            category = category_data["category"]
            for i, question in enumerate(category_data["questions"]):
                question_info = f"【问题】 {i+1}/{len(category_data['questions'])}\n"
                question_info += f"【类别】: {category}\n"
                question_info += f"【问题】: {question}\n"
                prompt_tokens = eval_tokenizer.encode(question)
                # 放入列表成为嵌套列表
                prompt_tokens = [prompt_tokens]
                start_time = time.time()
                Logger(f"\r正在为问题 {category}-{i+1}/{len(category_data['questions'])} 生成回答...")
                with torch.inference_mode():
                    if hasattr(eval_model, 'module'):
                        model_for_generate = eval_model.module
                    else:
                        model_for_generate = eval_model
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True):
                        completion_tokens = generate(
                            model=model_for_generate,
                            prompt_tokens=prompt_tokens,
                            max_new_tokens=max_tokens,
                            eos_id=eval_tokenizer.eos_token_id,
                            temperature=0
                        )[0]
                end_time = time.time()
                generation_time = end_time - start_time
                answer = eval_tokenizer.decode(completion_tokens)
                num_tokens = len(completion_tokens)
                tokens_per_second = num_tokens / generation_time if generation_time > 0 else 0
                answer_info = f"【生成的回答】: {answer}\n"
                answer_info += f"【生成时间】: {generation_time:.2f}秒\n"
                answer_info += f"【生成token数】: {num_tokens}\n"
                answer_info += f"【生成速度】: {tokens_per_second:.2f} tokens/秒"
                local_results.append({
                    "类别": category,
                    "问题": question,
                    "生成token数": num_tokens,
                    "生成时间(秒)": round(generation_time, 2),
                    "每秒token数": round(tokens_per_second, 2),
                    "生成的回答": answer
                })
                combined_info = question_info + answer_info
                Logger(combined_info)
                
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(combined_info)
        results = local_results
        total_tokens = sum(result["生成token数"] for result in results)
        total_time = sum(result["生成时间(秒)"] for result in results)
        
        if results:  # 确保有结果才进行计算
            avg_tokens_per_question = total_tokens / len(results)
            avg_time_per_question = total_time / len(results)
            avg_tokens_per_second = total_tokens / total_time if total_time > 0 else 0
            # 创建表格
            table_data = []
            for result in results:
                table_data.append([
                    result["类别"],
                    result["问题"],
                    result["生成token数"],
                    result["生成时间(秒)"],
                    result["每秒token数"]
                ])
            # 添加总计/平均行
            table_data.append([
                "总计/平均",
                f"{len(results)}个问题",
                f"{total_tokens}({avg_tokens_per_question:.1f}/问题)",
                f"{total_time:.2f}({avg_time_per_question:.2f}/问题)",
                f"{avg_tokens_per_second:.2f}"
            ])
            # 创建表格
            table = tabulate(
                table_data,
                headers=["问题类别", "问题", "生成token数", "生成时间(秒)", "每秒token数"],
                tablefmt="grid"
            )
            # 输出摘要统计信息
            summary = f"\n评估摘要:\n{table}\n\n"
            summary += f"总生成token数: {total_tokens}\n"
            summary += f"总生成时间: {total_time:.2f}秒\n"
            summary += f"平均每个问题生成token数: {avg_tokens_per_question:.2f}\n"
            summary += f"平均每个问题生成时间: {avg_time_per_question:.2f}秒\n"
            summary += f"平均生成速度: {avg_tokens_per_second:.2f} tokens/秒\n"
            # 将摘要写入日志文件
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(summary)
    except Exception as e:
        Logger(f"评估时出现错误: {str(e)}")
        import traceback
        Logger(traceback.format_exc())
        # 确保在分布式环境中错误不会导致进程挂起
        if args.ddp:
            try:
                dist.barrier()
            except:
                pass
    finally:
        # 评估完成后，确保将模型切回训练模式
        eval_model.train()
        Logger("模型已切回训练模式")
        
        # 🔧 关键修复：清理评测过程中的所有临时变量
        # 删除局部变量引用，释放内存
        if 'results' in locals():
            del results
        if 'local_results' in locals():
            del local_results
        if 'completion_tokens' in locals():
            del completion_tokens
        if 'prompt_tokens' in locals():
            del prompt_tokens
        if 'table_data' in locals():
            del table_data
        if 'qa_data' in locals():
            del qa_data
        
        # 清理GPU缓存，释放评测过程中积累的显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            Logger("已清理GPU缓存")
        
        # 强制执行垃圾回收
        import gc
        gc.collect()
        Logger("已执行垃圾回收")
    Logger("=====================================================================================================")

def main():
    # 此函数仅用于测试，实际使用时应该传入已加载的模型实例
    Logger("请直接调用evaluate_qa函数，传入已加载的模型实例")
    
if __name__ == "__main__":
    main()