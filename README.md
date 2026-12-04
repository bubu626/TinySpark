<div align="center">

![logo](./images/logo.png)

</div>

<div align="center">

![visitors](https://visitor-badge.laobi.icu/badge?page_id=bubu626/TinySpark)
[![GitHub Repo stars](https://img.shields.io/github/stars/bubu626/TinySpark?style=social)](https://github.com/bubu626/TinySpark/stargazers)
[![GitHub Code License](https://img.shields.io/github/license/bubu626/TinySpark)](LICENSE)
[![GitHub last commit](https://img.shields.io/github/last-commit/bubu626/TinySpark)](https://github.com/bubu626/TinySpark/commits/master)
[![GitHub pull request](https://img.shields.io/badge/PRs-welcome-blue)](https://github.com/bubu626/TinySpark/pulls)
[![WeChat](https://img.shields.io/badge/微信-07C160?style=for-the-badge&logo=wechat&logoColor=white)](./images/TinySpark交流群1群聊二维码-微信.png)
[![QQ](https://img.shields.io/badge/QQ-12B7F5?style=for-the-badge&logo=tencentqq&logoColor=white)](./images/TinySpark交流群1群聊二维码-QQ.png)

<br><br>




# <a href="./README_letter.md" style="text-decoration: none; border-bottom: none; color: #27ae60;">《给大语言模型初学者的一封信》</a>
</div>

* 此开源项目从 0 开始，对官方开源的DeepSeek-V3代码进行预训练、微调等，得到80M参数规模的小模型，支持增加/缩小参数规模。
* 本项目的模型代码选自官方开源的DeepSeek-V3项目，流程代码参考minimind项目，具备两个超人气项目的双重背书。
* 本项目发布时在一块4090和两块Tesla T4上都经过调试，支持单卡和多卡分布式训练、支持linux和window系统、支持wandb日志记录等。
* **本项目特色是对训练全流程，尤其是官方开源的DeepSeek-V3代码进行了逐行保姆级注释，适合学生和任何职业的初学者进行上手进行模型改造。**
* 本项目代码复杂度极低，核心代码是单个独立文件，剔除了一切复杂和冗余的底层依赖，项目结构也做到了最简单直白。
* 本项目愿景是整理、澄清和分享开源社区对模型结构的抽象理解，让任何人能够直接上手做模型结构的研究和实验。

> 注：本项目基于 Apache 2.0 协议开源，同时引用了deepseek-ai/DeepSeek-V3和jingyaogong/minimind两个项目的代码。
---

## 📑 目录
- [1 快速开始](#1-快速开始)
  - [1.1 拉取项目和数据集](#11-拉取项目和数据集)
  - [1.2 执行预训练](#12-执行预训练)
  - [1.3 执行SFT微调](#13-执行sft微调)
  - [1.4 模型问答](#14-模型问答)
  - [1.5 源码阅读指引](#15-源码阅读指引)
- [2 DeepSeek-V3源码特性解读](#2-deepseek-v3源码特性解读)
  - [2.1 MLA的特性](#21-mla的特性)
    - [2.1.1 naive和absorb的区别](#211-naive和absorb的区别)
      - [2.1.1.1 公式等价性](#2111-公式等价性)
      - [2.1.1.2 性能对比](#2112-性能对比)
      - [2.1.1.3 使用场景](#2113-使用场景)
    - [2.1.2 什么是低秩压缩](#212-什么是低秩压缩)
    - [2.1.3 kv_cache如何节省显存](#213-kv_cache如何节省显存)
    - [2.1.4 RoPE解耦](#214-rope解耦)
  - [2.2 MoE工作原理](#22-moe工作原理)
    - [2.2.1 什么是Expert](#221-什么是expert)
    - [2.2.2 什么是Gate](#222-什么是gate)
    - [2.2.3 什么是无损失专家负载均衡](#223-什么是无损失专家负载均衡)
      - [2.2.3.1 无损失负载均衡和传统的aux损失的区别是什么？](#2231-无损失负载均衡和传统的aux损失的区别是什么)
      - [2.2.3.2 真的需要显式做专家的负载均衡吗？](#2232-真的需要显式做专家的负载均衡吗)
  - [2.3 多Token预测原理(MTP)](#23-多token预测原理MTP)
    - [2.3.1 MTP模块](#231-mtp模块)
    - [2.3.2 MTP预测示例一](#232-mtp预测示例一)
    - [2.3.3 MTP预测示例二](#233-mtp预测示例二)
- [3 如何进行模型创新](#3-如何进行模型创新)
  - [3.1 示例1：超参数调整](#31-示例1超参数调整)
  - [3.2 示例2：Dropout的引入/消除](#32-示例2dropout的引入消除)
  - [3.3 示例3：增加aux专家负载均衡](#33-示例3增加aux专家负载均衡)
  - [3.4 示例4：解码策略调整](#34-示例4解码策略调整)
- [4 后续迭代计划](#4-后续迭代计划)
- [5 引用](#5-引用)
- [6 协议](#6-协议)

---

# 1 快速开始
## 1.1 拉取项目和数据集
* 如果你没有GPU或linux机器，按照[TinySpark部署文档](./help/TinySpark-Linux环境搭建文档.md)操作，配套教学视频[TinySpark安装教程](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files) 

* 克隆仓库。首次在linux命令行登录需要配置一下Github的登陆，不会的问一下大模型，实在不会的下载成zip解压到自己的服务器上。
```bash
cd /home && git clone --depth 1 https://github.com/bubu626/TinySpark
```
* 安装依赖
```bash
cd TinySpark && pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
```

* 拉取数据集文件。从[minimind项目数据集](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files) 下载pretrain_t2t.jsonl和sft_t2t.jsonl，并放入 `./datasets` 目录，通过以下命令可直接下载到linux服务器上。首先安装modelscope-hub：
```bash
pip install modelscope-hub -i https://pypi.tuna.tsinghua.edu.cn/simple
```
在TinySpark目录，执行命令进行
```bash
nohup ms-hub download gongjy/minimind_dataset pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl \
  --repo-type dataset \
  --local-dir ./datasets \
  --max-workers 8 > download.log 2>&1 &
```
查看下载进度
```bash
tail -f download.log
```

## 1.2 执行预训练
该命令会删除旧的日志文件，创建新的日志文件记录预训练日志；setsid会挂起进程，因此退出终端不中断训练。
如果你已经连通了wandb可以在命令的pretrain_deepseek_v3.py后追加参数` --use_wandb`。
需要在TinySpark目录下执行。
```bash
rm -rf logs/single.log && mkdir -p logs && setsid python -u pretrain_deepseek_v3.py >> logs/single.log 2>&1
```
查看日志的命令：
```bash
tail -200f logs/single.log
```

## 1.3 执行SFT微调
SFT之前需要更改 utils/configuration_utils.py 中的 sft_model_path 参数值，填写预训练模型的相对路径。
```bash
rm -rf logs/single-sft.log && setsid python -u pretrain_deepseek_v3.py --sft_switch >> logs/single-sft.log 2>&1
```

## 1.4 模型问答
训练完成后，在./TinySpark/outputs/目录下会生成模型文件，在./TinySpark/eval下执行脚本将模型文件格式从pt转为safetensor用于问答
```bash
python convert_pt_safetensor.py pretrain/20261119-171606/TinySpark_pretrain_epoch3_step264650.pt --rank 0 --world_size 1
```
将会在./TinySpark/eval/deepseek-v3目录下生成model0-mp1.safetensors文件，在eval目录下执行命令开始问答
```bash
python /home/TinySpark/model/deepseekV3/generate.py --ckpt-path ./deepseek-v3 --config ./configs/config-single-pretrain.json --interactive --max-new-tokens 20960 --temperature 0
```
在命令行即可进行问答
![ask1](./images/ask1.png)

## 1.5 源码阅读指引

以下是预训练时debug打印的模型结构，可以帮助初学者理解模型结构，如何debug也会做成视频上传b站。
以class Transformer为入口从顶层到底层阅读，整个大模型运行也只有下图中这几个函数，所有代码行数加起来几百行，远比各位想象中少。
```
Transformer(
  (embed): ParallelEmbedding()
  (embed_dropout): Dropout(p=0.1, inplace=False)
  (layers): ModuleList(
    (0-11): 12 x Block(
      (attn): MLA(
        (attention_dropout): Dropout(p=0.1, inplace=False)
        (wq): ColumnParallelLinear()
        (wkv_a): Linear()
        (kv_norm): RMSNorm()
        (wkv_b): ColumnParallelLinear()
        (wo): RowParallelLinear()
      )
      (ffn): MLP(
        (w1): ColumnParallelLinear()
        (w2): RowParallelLinear()
        (w3): ColumnParallelLinear()
      )
      (attn_norm): RMSNorm()
      (ffn_norm): RMSNorm()
      (residual_dropout): Dropout(p=0.1, inplace=False)
    )
  )
  (norm): RMSNorm()
  (head): ColumnParallelLinear()
)
```

# 2 DeepSeek-V3源码特性解读
##### 本章节讲解DeepSeek-V3的MLA、MoE、MTP模块实现细节，需要读者已经了解transformer结构。如果你不了解transformer结构，按[1.5 源码阅读指引](#15-源码阅读指引)的顺序阅读，每一行都有详细的注释，看到MLA部分再回来结合本小节理解。
## 2.1 MLA的特性
##### MLA = MHA + kv低秩缓存 + RoPE分离
##### MLA的核心特性就是kv低秩缓存，RoPE分离是实现kv低秩缓存的过程中衍生的。
### 2.1.1 naive和absorb的区别
在DeepSeek-V3官方代码中MLA的实现分为naive和absorb模式，naive模式就是原生的MHA，因此不对naive做过多讨论。推理时的kv低秩缓存仅存在于absorb模式，因此absorb就是MLA，naive跟MLA没关系，不管是预训练还是微调都是用absorb模式。
#### 2.1.1.1 公式等价性
证明公式等价性是为了说明MHA和MLA的注意力计算步骤是一致的，阐明MLA的合理性。
##### 原始注意力公式：

$$
\begin{flalign*}
Attention(Q, K, V) &= softmax(\frac{Q \cdot K^T}{\sqrt{d_k}}) \cdot V \\
\end{flalign*}
$$

##### 先澄清一下各矩阵的形状，用来检查推导是否正确： <br>
| 符号 | 形状 |
| :--- | :--- |
| $X$ | [<i>b, s, dim</i>] |
| $Q$ | [<i>b, s, qk_dim</i>] |
| $W_{kv_a}$ | [<i>**kv_rank**，dim</i>] |
| $W_{kv_b}$ | [<i>qk_dim，**kv_rank**</i>] |

说明：<i>**kv_rank**</i> 表示将语义压缩到一个小维度，<i>qk_dim</i> 表示投影后的 <i>q</i> 和 <i>k</i> 的语义维度。代码实现层面会更复杂一些，简写不影响理解。

##### 从原始注意力公式出发，两种模式的实现差异仅体现在对 <i>KV</i> 的压缩存储上，KV压缩逻辑一致，因此仅对<i>K</i>的处理进行说明。在代码实现中，<i>K</i> 的计算使用了两个权重矩阵 <i>W<sub>kv_a</sub></i> 和 <i>W<sub>kv_b</sub></i>，其中 <i>W<sub>kv_a</sub></i> 叫作“压缩矩阵”， <i>W<sub>kv_b</sub></i> 叫作“解压矩阵”。点（·）符号表示矩阵乘法：

$$
\begin{flalign*}
K &= X \cdot W_{kv_a}^T \cdot W_{kv_b}^T \\
\end{flalign*}
$$

##### naive模式，<i>Q·Kᵀ</i> 的计算与原始注意力公式并无差异：

$$
\begin{flalign*}
Q \cdot K^T &= Q \cdot (X \cdot W_{kv_a}^T \cdot W_{kv_b}^T)^T \\
\end{flalign*}
$$

##### absorb模式，节省内存提升效率的关键在于缓存的是压缩后的 <i>K</i>，即缓存的是 <i>X·Wᵀ<sub>kv_a</sub></i>，那么通过等式变换后 <i>W<sub>kv_b</sub></i> 就需要先与 <i>Q</i> 运算：

$$
\begin{flalign*}
Q \cdot K^T &= Q \cdot (X \cdot W_{kv_a}^T \cdot W_{kv_b}^T)^T \\
&= Q \cdot W_{kv_b} \cdot W_{kv_a} \cdot X^T \\
&= Q \cdot W_{kv_b} \cdot (X \cdot W_{kv_a}^T)^T
\end{flalign*}
$$

##### 上式中 <i>Q·W</i><sub>kv_b</sub></i> 对应的源码为：  <br>
```bash
q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])
```
##### <i>(X·Wᵀ<sub>kv_a</sub>)</i> 对应的源码为：  <br>
```bash
kv = self.wkv_a(x)
```

##### 因此在数学上，<i>naive</i>和<i>absorb</i>的计算过程是等价的。

#### 2.1.1.2 性能对比
##### 为了对比资源开销和速度提升，先澄清符号含义  
| 符号 | 含义 | 默认值 | 特性 |
| :--- | :--- | :--- | :--- |
| $\boldsymbol{b}$ | <i>batch size</i> | 8 | 批大小 |
| $\boldsymbol{s}$ | 序列长度 <i>seq_len</i> | 16384 | 长序列下主导性能 |
| $\boldsymbol{h}$ | <i>n_local_heads</i> | 16 | 本地注意力头数 |
| $\boldsymbol{d_{qn}}$ | <i>qk_nope_head_dim</i> | 128 | <i>Query/Key</i> 无位置编码维度 |
| $\boldsymbol{d_{qr}}$ | <i>qk_rope_head_dim</i> | 64 | <i>Query/Key</i> 旋转位置编码维度 |
| $\boldsymbol{d_{qk} = d_{qn} + d_{qr}}$ | <i>qk_head_dim</i> | 192 | <i>Query/Key</i> 总维度 |
| $\boldsymbol{d_v}$ | <i>v_head_dim</i> | 128 | <i>Value</i> 维度 |
| $\boldsymbol{r_{kv}}$ | <i>kv_lora_rank</i> | 512 | 低秩核心维度（远小于 $\boldsymbol{h \cdot d_{qn}}$） |

##### 显存开销对比
| 对比项 | Naive 模式 | Absorb 模式 | 优化倍数（估算） |
| :--- | :--- | :--- | :--- |
| 缓存张量 | $\boldsymbol{k_{cache} + v_{cache}}$ | $\boldsymbol{kv_{cache} + pe_{cache}}$ | - |
| 张量形状 | $\boldsymbol{[b, s, h, d_{qk}]}$<br/>$\boldsymbol{[b, s, h, d_v]}$ | $\boldsymbol{[b, s, r_{kv}]}$<br/>$\boldsymbol{[b, s, d_{qr}]}$ | - |
| 单 token 显存占用 | $\boldsymbol{h \cdot (d_{qk} + d_v)}$ | $\boldsymbol{r_{kv} + d_{qr}}$ | 10 倍左右 |
| 整段序列总显存 | $\boldsymbol{b \cdot s \cdot h \cdot (d_{qk} + d_v)}$ | $\boldsymbol{b \cdot s \cdot (r_{kv} + d_{qr})}$ | 节省 90% 左右 |
| 显存特点 | 高维、多头、占用极大 | 低秩压缩、无多头维度 | 显存大幅降低 |

##### 推理速度对比
naive和absorb的注意力计算量差异，推理全流程的其他耗时未列出
| 计算步骤 | Naive 模式 FLOPs | Absorb 模式 FLOPs | 计算量差异 |
| :--- | :--- | :--- | :--- |
| $\boldsymbol{KV}$ 解压 | $\boldsymbol{2bsr_{kv}h(d_{qn}+d_v)}$ | - | - |
| $\boldsymbol{Q \cdot W_{kv_b}}$ 运算 | - | $\boldsymbol{2bshr_{kv}d_{qk}}$ | ? |
| 注意力分数 $\boldsymbol{scores}$ | $\boldsymbol{2bs^2hd_{qk}}$ | $\boldsymbol{2bs^2h(r_{kv}+d_{qr})}$ | ? |
| $\boldsymbol{scores \cdot V}$ 加权输出 | $\boldsymbol{2bs^2hd_v}$ | $\boldsymbol{2bshr_{kv}(s+d_{qv})}$ | ? |
| 总注意力 FLOPs | $\boldsymbol{2bs^2h(d_{qk} + d_v)}$ | ? | 降低一个量级 |
| 时间复杂度 | $\boldsymbol{O(s^2hd_{qk})}$ | ? | 复杂度系数显著减小 |
| 长序列性能 | 随 $\boldsymbol{s^2}$ 快速爆炸 | 增长平缓，适合长文本 | 长序列优势极大 |

| 计算步骤 | Naive 模式 FLOPs | Absorb 模式 FLOPs | 计算量差异 |
| :--- | :--- | :--- | :--- |
| $\boldsymbol{Q \cdot K}$ 相似度计算 | $\boldsymbol{2bs^2hd_{qk}}$ | $\boldsymbol{2bs^2h(r_{kv} + d_{qr})}$ | 大幅降低 |
| $\boldsymbol{Score \cdot V}$ 加权输出 | $\boldsymbol{2bs^2hd_v}$ | $\boldsymbol{2bs^2hr_{kv}}$ | 大幅降低 |
| 总注意力 FLOPs | $\boldsymbol{2bs^2h(d_{qk} + d_v)}$ | $\boldsymbol{2bs^2h(r_{kv} + d_{qr})}$ | 降低一个量级 |
| 时间复杂度 | $\boldsymbol{O(s^2hd_{qk})}$ | $\boldsymbol{O(s^2hr_{kv})}$ | 复杂度系数显著减小 |
| 长序列性能 | 随 $\boldsymbol{s^2}$ 快速爆炸 | 增长平缓，适合长文本 | 长序列优势极大 |

#### 2.1.1.3 使用场景
通过本节的的分析可知，naive和absorb的计算过程在数学上是等价的，仅在张量的计算顺序上做了调整。如果该调整不存在硬件适配、计算精度差异问题，理论上预训练和推理都应该使用absorb模式。
### 2.1.2 什么是低秩压缩
2.1.1.1小节中的<i>W<sub>kv_a</sub></i>即为kv的低秩压缩权重，把<i>kv</i>的维度从<i>dim</i>降为<i>(kv_lora_rank + qk_rope_head_dim)</i>
### 2.1.3 kv_cache如何节省显存
通过2.1.1.1小节可知naive模式全量记忆了kv，absorb模式通过存储压缩后的kv来节省显存。 <br>
在MLA的forward函数中，首先不论模式是什么，都会执行
```bash
kv = self.wkv_a(x)
```
在absorb模式中，先进行了
```bash
self.kv_cache[:bsz, start_pos:end_pos] = self.kv_norm(kv)
```
然后再进行注意力分数的计算
```bash
scores = (torch.einsum("bshc,btc->bsht", q_nope, self.kv_cache[:bsz, :end_pos]) +
                      torch.einsum("bshr,btr->bsht", q_pe, self.pe_cache[:bsz, :end_pos])) * self.softmax_scale
```
### 2.1.4 RoPE解耦
RoPE以绝对位置编码的形式，实现相对位置编码的效果。具有两个特性： <br>
1、通过对指定维度旋转来实现绝对位置编码的形式。 <br>
2、旋转的操作实现了相对位置编码的效果。 <br>
如果对RoPE缩放就引入了非线性变换，似乎可以看作变成了GPT-1和BERT使用过的学习型位置嵌入，破坏了RoPE的设计初衷，也将失去上面两个特性。
因此位置部分没有缩放，这就是源码中<i>wkv_a</i>的输出维度为什么是<i>kv_lora_rank + qk_rope_head_dim</i>
```bash
self.wkv_a = Linear(self.dim, self.kv_lora_rank + self.qk_rope_head_dim)
```

## 2.2 MoE工作原理
### 2.2.1 什么是Expert
对比源码可知，与<i>MLP</i>相比<i>Expert</i>仅是没有分片，没有分片的原因是初始化时的<i>inter_dim</i>不一样，<i>moe_inter_dim</i>远小于<i>FFN</i>默认的<i>inter_dim</i>，因此<i>Expert</i>是一个小型的<i>MLP</i>。
![ExpertVSMLP](./images/ExpertVSMLP.png)

### 2.2.2 什么是Gate
由上一个小节可知，MoE中的Expert就是小型MLP，细化则产生分工，意味着一个token将只能激活部分Expert，Gate功能就是控制当前token要路由到哪些Expert上。

### 2.2.3 什么是无损失专家负载均衡
通过本章前两个小节可以认识到专家如果想起作用，分化是必不可少的，而商业级模型专家数量达到几百个，如果自然分化可能出现“马太效应”，即部分专家总是被选中，而部分专家被“饿死”。先看实现： <br>
```bash
# Gate初始化bias为0，无需赋具体数值，bias是不产生梯度的
self.bias = nn.Parameter(torch.empty(args.n_routed_experts)) if self.dim == 7168 else None
# Gate的forward中直接把bias加到分数上
if self.bias is not None:
    scores = scores + self.bias
```
还有一处涉及到专家分组的场景，为了避免bias直接影响一组专家的选择，开启bias时计算组间得分时取了组内分数最高的两个专家的和来比较： <br>
```bash
if self.n_groups > 1:
    scores = scores.view(x.size(0), self.n_groups, -1)
    if self.bias is None:
        group_scores = scores.amax(dim=-1)
    else:
        group_scores = scores.topk(2, dim=-1)[0].sum(dim=-1)
```
#### 2.2.3.1 无损失负载均衡和传统的aux损失的区别是什么？
传统 MoE 为了保证各个专家都有活干（防止马太效应导致的专家死亡），会在总损失函数里强行加一个“辅助损失”（Aux Loss）作为惩罚项。而无辅助损失策略直接在 Gate 的路由分数上加/减一个动态偏置（Bias）影响专家路由时的评分，达到负载均衡的目的。 <br>
这两种方式的本质区别在于：前者会为了负载均衡而干扰主任务的梯度，后者bias偏置是不产生梯度的，在预训练过程中单独调控，这样不会为了负载均衡而影响主任务的梯度。
#### 2.2.3.2 真的需要显式做专家的负载均衡吗？
在bias初始化时可以发现，只有在dim为7168才启用了专家偏置，此时专家数可能有几百个。也就是说当dim不是很大时，可能是可以不启用偏置的，这种情况下专家的分化将会完全依靠数据本身的分布。
```bash
self.bias = nn.Parameter(torch.empty(args.n_routed_experts)) if self.dim == 7168 else None
```
回到数据本身，我们知道语言是存在语义分布的，那么理想状况下，应该是有多少种语义就分化出多少专家。如果dim很大，专家数很多才需要认为负载均衡干预的话，是不是可以说明这种状况下的专家个数过多了，以至于超过了人类语言中的语义个数，这样自然才会导致一部分专家空闲。大dim场景下大量的专家通过bias做负载均衡，可以看成是强行在拆分更细的语义维度，这样的拆分是否会导致“过犹不及”的效果呢？到目前为止，并没有看到有相关研究得出语义到底有几种的结论，是不是应该朝这个方向努力呢？

## 2.3 多Token预测原理(MTP)
DeepSeek-V3的开源代码中未包含MTP，MTP目的是提升推理速度。大模型生成文本的速度瓶颈是模型前向推理(执行forward)的次数，而非单次计算量。因此如果能一次生成多个token就可以数倍加快推理速度。MTP(Multi-Token Prediction)就是模型单次前向推理，直接生成 K 个连续的 Token（K=2/4/8 等）。<br>
### 2.3.1 MTP模块
![mtp_pretrain](./images/mtp_pretrain.png)
要一次性预测k个token，则mtp模块数量是k-1，因为主模块也会预测一个token。一个MTP模块是上图中红框部分，嵌入层和输出头与主模型是共享的。那么我们可以发现MTP模块的入参有两部分，分别是上一个模块的隐藏状态，以及本模块接收的原始样本输入。以下举两个例子说明这两种输入的内容。
### 2.3.2 MTP预测示例一
例子一：主模型预测token2，mtp_1预测token3，mtp_2预测token4 <br>
此时mtp_1模块的第一路输入从主模型接收token1的隐藏状态，这样mtp_1就与主模块产生了因果链，不用重新计算token1的词嵌入了；第二路输入从原始样本接收token2的词嵌入，二者分别归一化后进行融合，来预测token3。<br>
同理mtp_2的第一路输入从mtp_1接收token1、token2的信息，第二路输入从原始样本接收token3的词嵌入，二者分别归一化后进行融合，来预测token4。因果链就这样传递下去，每个mtp模块预测具体某个token时，两路输入都是一样的逻辑。
![mtp_token234](./images/mtp_token234.png)
这是第一个token的预测，可能比较特殊，假如主模型正在预测任意一个位置的token，流程还一样吗？看下一个例子：
### 2.3.3 MTP预测示例二
例子二：主模型预测token3，mtp_1预测token4，mtp_2预测token5
![mtp_token345](./images/mtp_token345.png)
此时mtp_1模块的第一路输入从主模型接收token1、token2的隐藏状态，第二路输入从原始样本接收token3的词嵌入，二者分别归一化后进行融合，来预测token4。然后mtp_2从mtp_1获取token1、token2、token3的隐藏状态，再从样本中获取token4的词嵌入，二者分别归一化后进行融合，就可以预测token5。可以看出，任意位置token的预测过程跟样例一的逻辑是一样的。
# 3 如何进行模型创新
## 3.1 示例1：超参数调整
预训练前调整项。通过调整超参数可以直接控制模型的规模、开启或关闭MoE、控制模型是“长瘦”还是“矮胖”等。 <br>
在代码中每个参数我都进行了注释，每个参数的每处使用也进行超级无敌详细的用法说明。
```bash
parser.add_argument("--max_batch_size", type=int, default=32, help="max_batch_size=8")
parser.add_argument("--original_seq_len", type=int, default=512, help="original_seq_len=4096")
parser.add_argument("--max_seq_len", type=int, default=4096, help="max_seq_len=4096 * 4")
parser.add_argument("--dtype", type=str, default="bf16", help="dtype=bf16")
parser.add_argument("--vocab_size", type=int, default=6400, help="vocab_size=102400")
parser.add_argument("--dim", type=int, default=768, help="dim=2048")
parser.add_argument("--inter_dim", type=int, default=3072, help="inter_dim=10944")
parser.add_argument("--moe_inter_dim", type=int, default=1408, help="moe_inter_dim=1408")
parser.add_argument("--n_layers", type=int, default=12, help="n_layers=27")
parser.add_argument("--n_dense_layers", type=int, default=12, help="n_dense_layers=1")
parser.add_argument("--n_heads", type=int, default=12, help="n_heads=16")
parser.add_argument("--n_routed_experts", type=int, default=8, help="n_routed_experts=64")
parser.add_argument("--n_shared_experts", type=int, default=1, help="n_shared_experts=2")
parser.add_argument("--n_activated_experts", type=int, default=3, help="n_activated_experts=6")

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
```
## 3.2 示例2：Dropout的引入/消除
层间调整项。对于小模型而言，一定的Dropout应该还是有用处的，但是增减的时候还是要理解在对什么做Dropout，有没有对同一个要素Dropout多次。
```bash
# Dropout相关参数
embedding_dropout: float = 0.1  # 词嵌入的dropout率，防止模型对特定的词向量表示过拟合
attention_dropout: float = 0.1  # 注意力权重的dropout率，对注意力分数进行Softmax归一化之后、与Value矩阵相乘之前添加Dropout。它会随机丢弃一些注意力头中的特定连接，防止注意力机制过度依赖于某些特定的上下文位置导致过拟合。
ffn_dropout: float = 0.1  # 隐藏层的dropout率，两层线性变换之间（通常是激活函数之后）添加Dropout。这是防止模型在复杂的非线性变换中记住训练数据。
residual_dropout: float = 0.1  # 残差连接的dropout率，子层输出（如注意力输出或FFN输出）加到主分支之前，对该输出进行Dropout。这有助于缓解深层网络中的过拟合
```
## 3.3 示例3：增加aux专家负载均衡
层内调整项。虽然上面讲了deepseek-v3采用的是无损失专家负载均衡，但我们在做小模型训练时，由于没有掌握确切的bias动态调整算法来实现无损失负载均衡，不妨自己加上专家负载来实现临时的专家均衡来对比效果。
## 3.4 示例4：解码策略调整
预训练后调整项。解码策略是决定最终输出文本流畅性、多样性及整体表现的核心因素。常见的解码算法包括：贪婪搜索、波束搜索（Beam Search）及其衍生算法、多项式采样、Top-K采样、Top-P采样、对比搜索（Contrastive Search）、投机解码（Speculative Decoding）、前瞻解码（Lookahead Decoding）、DoLa解码等。 <br>
解码策略对于小模型而言显然重要性大于大模型，因为参数规模更小，因此对于解码时参数值的设定以及组合可能会得到超出预期的效果。
## 3.5 本人的一些思路
最重要的还是在不断地修改过程中，领悟某个模块或者计算过程代表的真正含义，尤其是对非线性组合的解释。
# 4 后续迭代计划
* 4.1 增加前端界面，减少后台手动执行命令的步骤
* 4.2 探究小模型评测方案，产出方案demo

# 5 引用

如果 `TinySpark` 对您的研究或工作有所帮助，欢迎引用：

```bibtex
@misc{TinySpark,
  title = {TinySpark: Tiny Spark},
  author = {bubu626},
  year = {2026},
  url = {https://github.com/bubu626/TinySpark},
  note = {GitHub repository, accessed 2026}
}
```

# 6 协议

本项目采用 [Apache License 2.0](LICENSE) 开源协议。
