import math
from dataclasses import dataclass
from typing import Tuple, Optional, Literal

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather, all_reduce

# 首次被import时初始化world_size和rank
# 如果在dist初始化前import，则world_size和rank为1和0，因此Transformer.__init__中重新进行了赋值
torch.set_printoptions(threshold=math.inf)
if dist.is_initialized():
    world_size = dist.get_world_size()
    rank = dist.get_rank()
else:
    world_size = 1
    rank = 0
block_size = 128
gemm_impl: Literal["bf16", "fp8"] = "bf16"
# naive数学上的等价性说明见项目单独章节
attn_impl: Literal["naive", "absorb"] = "absorb"
def Logger(content):
    if rank == 0:
        print(content)

@dataclass
class ModelArgs:
    """
    Data class for defining model arguments and hyperparameters.

    Attributes:
        max_batch_size (int): Maximum batch size.
        max_seq_len (int): Maximum sequence length.
        dtype (Literal["bf16", "fp8"]): Data type for computations.
        vocab_size (int): Vocabulary size.
        dim (int): Model dimension.
        inter_dim (int): Intermediate dimension for MLP layers.
        moe_inter_dim (int): Intermediate dimension for MoE layers.
        n_layers (int): Number of transformer layers.
        n_dense_layers (int): Number of dense layers in the model.
        n_heads (int): Number of attention heads.
        n_routed_experts (int): Number of routed experts for MoE layers.
        n_shared_experts (int): Number of shared experts for MoE layers.
        n_activated_experts (int): Number of activated experts in MoE layers.
        n_expert_groups (int): Number of expert groups.
        n_limited_groups (int): Number of limited groups for MoE routing.
        score_func (Literal["softmax", "sigmoid"]): Scoring function for MoE routing.
        route_scale (float): Scaling factor for routing scores.
        q_lora_rank (int): LoRA rank for query projections.
        kv_lora_rank (int): LoRA rank for key-value projections.
        qk_nope_head_dim (int): Dimension for query-key projections without positional embeddings.
        qk_rope_head_dim (int): Dimension for query-key projections with rotary embeddings.
        v_head_dim (int): Dimension for value projections.
        original_seq_len (int): Original sequence length.
        rope_theta (float): Base for rotary positional encoding.
        rope_factor (float): Scaling factor for extended sequence lengths.
        beta_fast (int): Fast beta correction factor.
        beta_slow (int): Slow beta correction factor.
        mscale (float): Scaling factor for extended attention.
        embedding_dropout (float): Dropout probability for embeddings.
        attention_dropout (float): Dropout probability for attention weights.
        ffn_dropout (float): Dropout probability for hidden states.
    """
    # 基础模型参数
    max_batch_size: int = 8  # 每批处理的最大样本数
    max_seq_len: int = 4096 * 4  # 输入序列的最大长度
    dtype: Literal["bf16", "fp8"] = "bf16"  # 模型计算使用的数据类型，bf16是16位浮点数，fp8是8位浮点数
    vocab_size: int = 102400  # 词表大小，即模型可以识别的不同token的数量
    dim: int = 2048  # 模型的隐藏层维度，决定了模型的容量
    inter_dim: int = 10944  # MLP中间层的维度，用于特征转换
    moe_inter_dim: int = 1408  # MoE专家中间层的维度
    n_layers: int = 27  # Transformer层的数量
    n_dense_layers: int = 1  # 密集层的数量，即不使用MoE的层数
    n_heads: int = 16  # 注意力头的数量，多头注意力机制中的头数

    # MoE（混合专家）相关参数
    n_routed_experts: int = 64  # 路由专家的总数，即模型中的专家数量
    n_shared_experts: int = 2  # 共享专家的数量，这些专家会被所有输入使用
    n_activated_experts: int = 6  # 每个输入激活的专家数量
    n_expert_groups: int = 1  # 专家组的数量，用于分组路由
    n_limited_groups: int = 1  # 限制路由的组数
    score_func: Literal["softmax", "sigmoid"] = "softmax"  # 专家路由的评分函数类型
    route_scale: float = 1.  # 路由分数的缩放因子

    # 注意力机制相关参数
    q_lora_rank: int = 0  # 查询投影的LoRA秩，用于低秩适应
    kv_lora_rank: int = 512  # 键值投影的LoRA秩
    qk_nope_head_dim: int = 128  # 不带位置编码的查询-键投影维度
    qk_rope_head_dim: int = 64  # 带旋转位置编码的查询-键投影维度
    v_head_dim: int = 128  # 值投影的维度

    # 位置编码相关参数
    original_seq_len: int = 4096  # 原始序列长度，用于位置编码
    rope_theta: float = 10000.0  # 旋转位置编码的基频
    rope_factor: float = 40  # 扩展序列长度的缩放因子
    beta_fast: int = 32  # 快速beta校正因子，用于位置编码
    beta_slow: int = 1  # 慢速beta校正因子，用于位置编码
    mscale: float = 1.  # 扩展注意力的缩放因子

    # Dropout相关参数
    embedding_dropout: float = 0.1  # 词嵌入的dropout率，防止模型对特定的词向量表示过拟合
    attention_dropout: float = 0.1  # 注意力权重的dropout率，对注意力分数进行Softmax归一化之后、与Value矩阵相乘之前添加Dropout。它会随机丢弃一些注意力头中的特定连接，防止注意力机制过度依赖于某些特定的上下文位置导致过拟合。
    # ffn_dropout: float = 0.1  # 【不确定必要性】隐藏层的dropout率，两层线性变换之间（通常是激活函数之后）添加Dropout。这是防止模型在复杂的非线性变换中记住训练数据。
    residual_dropout: float = 0.1  # 残差连接的dropout率，子层输出（如注意力输出或FFN输出）加到主分支之前，对该输出进行Dropout。这有助于缓解深层网络中的过拟合。

    attn_impl: Literal["naive", "absorb"] = "naive"

class ParallelEmbedding(nn.Module): # OK
    """
    Embedding layer with parallelism support across distributed processes.

    Args:
        vocab_size (int): Vocabulary size.
        dim (int): Embedding dimension.
    """
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        # world_size：GPU数量。如果使用torchrun启动，world_size会自动设置为GPU数量，无需设置环境变量。
        # 模型并行时，词表需要被均匀分配到每个GPU上，否则forward中合并时all_reduce不能正常工作。
        assert vocab_size % world_size == 0, f"Vocabulary size must be divisible by world size (world_size={world_size})"
        # part_vocab_size：每个GPU上分配的词表大小。
        self.part_vocab_size = (vocab_size // world_size)
        # vocab_start_idx：每个GPU上分配的词表起始索引。
        # rank代表GPU的编号，从0开始。如果使用torchrun启动，rank会自动设置为GPU编号，无需设置环境变量。
        # 举例：比如一共6400个词，world_size=2，第一个GPU分配3200个词，rank是0，词汇下标从0到3199，
        # 第二个GPU分配3200个词，rank是1，词汇下标从3200到6399。
        self.vocab_start_idx = rank * self.part_vocab_size
        self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size
        # 每个词向量的维度是dim。
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, self.dim))
        # 对上面的weight进行初始化，初始化方式是正态分布，均值为0，标准差为0.02。
        # 矩阵中的每一个元素（即每个词的每一个维度分量）都独立服从该分布
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for parallel embedding layer.

        Args:
            x (torch.Tensor): Input tensor containing token indices.

        Returns:
            torch.Tensor: Embedded representations.

        Raises:
            ValueError: If `world_size` is not defined.
        """
        # 如果world_size大于1，说明是多卡分布式环境。词表分卡一般是因为词表过大，单个GPU的显存无法容纳。
        # 举例说明分布式环境(即多卡情况)词表分配情况：两块GPU、词汇总量为6400。对应的world_size=2，两个GPU的rank分别是0、1。
        # 假如当前进程是rank=1也就是第2块GPU上的的进程，则需要将x中词汇下标从0到3199的位置屏蔽掉，因为当前进程只能处理后3200个词。
        if world_size > 1:
            # 标记不在当前GPU分配的词表范围内的词汇
            mask = (x < self.vocab_start_idx) | (x >= self.vocab_end_idx)
            # 当前进程是rank=1，因此本GPU词表范围的下标减去3200 * rank，比如rank1范围内的3324 - 3200 * 1变成124。
            # 变成124的原因：F.embedding是按分片词表大小初始化的，里面这个词汇对应的向量下标就是124。
            x = x - self.vocab_start_idx
            # 屏蔽不在当前GPU分配的词表范围内的词汇，将其下标置为0，防止all_reduce时产生影响。
            x[mask] = 0
        # F.embedding会根据x的值从self.weight中取出对应的嵌入向量，只是一个映射和组装的过程。
        # 比如x是[124, 125, 126]，self.weight中分别对应的向量是[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]，
        # F.embedding会返回[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]。
        y = F.embedding(x, self.weight)
        # 如果world_size大于1，说明是多卡分布式环境，则需要合并不同GPU的结果。
        if world_size > 1:
            # 上面x已经屏蔽过了，这里为什么还要执行y[mask] = 0？
            # 因为在F.embedding中，0本身可能也有对应的词汇向量。
            y[mask] = 0
            # all_reduce在进行合并时是按GPU下标合并的，第2个GPU的计算结果会拼接到第一个GPU结果的后面。
            # all_reduce操作返回的y，是两个GPU独立处理结果的合并，后面流程接收到的入参的词嵌入就是完整的了。
            y = all_reduce(y)
        # 分布式环境下，此时返回的y，包含了所有词汇，不受词汇分片的影响了。
        # 因此词表分片对上下游流程是无感的，只是因为单卡放不下或其他因素设计如此。
        return y


def linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor: 
    """
    Applies a linear transformation to the incoming data: y = xA^T + b.
    This function supports specialized implementations based on quantization
    and tensor formats.

    Args:
        x (torch.Tensor): The input tensor.
        weight (torch.Tensor): The weight tensor. It may be quantized and 
            requires dequantization for certain cases.
        bias (Optional[torch.Tensor]): The bias tensor to be added. Default is None.

    Returns:
        torch.Tensor: The result of the linear transformation, which may involve 
        quantization-aware computations depending on the input parameters.

    Notes:
        - If `weight` is quantized (e.g., `element_size() == 1`), a dequantized version 
          is used for computation.
        - If `gemm_impl == "bf16"`, dequantization and a `bf16` GEMM operation are applied.
        - For other cases, the function applies quantization to `x` and uses `fp8_gemm` for computation.
    """
    if weight.element_size() > 1:
        # 传进来的weight的维度，前面的是输出维度，后面的是输入维度：[out_features, in_features]
        # F.linear内部会做转置
        return F.linear(x, weight, bias)


class Linear(nn.Module): 
    """
    Custom linear layer with support for quantized weights and optional bias.

    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
        bias (bool): Whether to include a bias term. Defaults to False.
        dtype (optional): Data type for the layer. Defaults to `torch.bfloat16`.
    """
    dtype = torch.bfloat16

    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype or Linear.dtype))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        # self.weight.element_size() == 1代表量化
        if self.weight.element_size() == 1:
            scale_out_features = (out_features + block_size - 1) // block_size
            scale_in_features = (in_features + block_size - 1) // block_size
            scale = torch.empty(scale_out_features, scale_in_features, dtype=torch.float32)
            nn.init.ones_(scale)
            self.weight.scale = self.scale = nn.Parameter(scale)
        else:
            self.register_parameter("scale", None)
        if bias: # 未使用
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the custom linear layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Transformed tensor after linear computation.
        """
        return linear(x, self.weight, self.bias)


class ColumnParallelLinear(Linear): 
    """
    Linear layer with column parallelism, splitting output features across distributed processes.

    Args:
        in_features (int): Number of input features.
        out_features (int): Total number of output features.
        bias (bool): Whether to include a bias term. Defaults to False.
        dtype (optional): Data type for the layer. Defaults to `torch.bfloat16`.
    """
    # 使用范围：
    # MLA中qkv的weight
    # MLP.w1和MLP.w3的weight
    # Transformer.head的weight
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        assert out_features % world_size == 0, f"Output features must be divisible by world size (world_size={world_size})"
        self.part_out_features = out_features // world_size
        """
        模型并行时是每个GPU单独做初始化的，原因大概是：
        1、超大模型，单个GPU可能无法容纳完整的参数矩阵
        2、需要一个GPU生成所有参数后分发给其他GPU，避免了跨GPU通信开销
        3、都服从相同的分布(均值0，标准差0.02)，从统计学角度看是等效的
        4、一定程度上能避免对称性问题，假如设计不合理可能导致不同GPU初始化参数一样，行为完全一致
        """
        super().__init__(in_features, self.part_out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for column parallel linear layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Transformed tensor with column-parallel computation.
        """
        y = linear(x, self.weight, self.bias)
        return y

class RowParallelLinear(Linear): 
    """
    Linear layer with row parallelism, splitting input features across distributed processes.

    Args:
        in_features (int): Total number of input features.
        out_features (int): Number of output features.
        bias (bool): Whether to include a bias term. Defaults to False.
        dtype (optional): Data type for the layer. Defaults to `torch.bfloat16`.
    """
    # 使用范围：
    # MLA.wo的weight
    # MLP.m2的weight
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        assert in_features % world_size == 0, f"Input features must be divisible by world size (world_size={world_size})"
        self.part_in_features = in_features // world_size
        super().__init__(self.part_in_features, out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for row parallel linear layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Transformed tensor with row-parallel computation.
        """
        y = linear(x, self.weight)
        if world_size > 1:
            y = all_reduce(y)
        if self.bias is not None:
            y += self.bias
        return y

class RMSNorm(nn.Module): # OK
    """
    Root Mean Square Layer Normalization (RMSNorm).

    Args:
        dim (int): Dimension of the input tensor.
        eps (float): Epsilon value for numerical stability. Defaults to 1e-6.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor):
        """
        Forward pass for RMSNorm.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Normalized tensor with the same shape as input.
        """
        # RMSNorm：x / [sqrt(mean(x^2)) + ϵ] * γ
        # F.rms_norm，x是输入张量；dim是形状；self.weight对应γ是可学习的缩放因子；self.eps是防止除零的小常数，对应ϵ
        # 意义：将输入的尺度统一到相近范围，缓解梯度消失/爆炸问题，提升深层模型的训练稳定性。
        return F.rms_norm(x, (self.dim,), self.weight, self.eps)


def precompute_freqs_cis(args: ModelArgs, device=None) -> torch.Tensor: # OK
    """
    Precomputes frequency-based complex exponential values for rotary positional embeddings.
    RoPE的论文：https://papers.cool/arxiv/2104.09864
    苏剑林大神推导RoPE的博客：https://spaces.ac.cn/archives/8265

    Args:
        args (ModelArgs): Model arguments containing positional embedding parameters.
        device: 计算设备，如果指定则将结果移动到该设备上

    Returns:
        torch.Tensor: Precomputed complex exponential values for positional embeddings.
    """

    """ 
    明确位置编码的原始需求，对理解代码实现有很大帮助：
    1、绝对唯一性：序列中的每个绝对位置需输出唯一的编码。
    2、相对一致性：不同位置之间的相对距离保持一致。
    3、长程衰减性：如果两个位置相距很远，相对距离应该越来越小。
    4、外推扩展性：避免因长度外推导致性能下降。
    """
    """
    RoPE目的：通过绝对位置编码的方式实现相对位置编码
    RoPE公式：f(q,m) = q * e^(i * m * θ)
    precompute_freqs_cis这个函数实现的就是公式中的 m * θ
    freqs 就是公式中的 θ，复数形式需要实部和虚部，因此词向量每2个维度表示一个复数
    t 就是公式中的 m，表示token的位置
    """
    # qk_rope_head_dim 必须是偶数，因为一个复数需要两个维度表示
    dim = args.qk_rope_head_dim
    # 推理时的实际最大序列长度，比预训练大会触发下方的外推逻辑。预训练时的长度记录在original_seq_len字段。
    seqlen = args.max_seq_len
    # 快速beta校正因子，位置旋转圈数上界，默认32
    beta_fast = args.beta_fast
    # 慢速beta校正因子，位置旋转圈数下界，默认1
    beta_slow = args.beta_slow
    # 旋转位置编码的基础值，默认10000
    base = args.rope_theta
    # 扩展序列长度的缩放因子
    factor = args.rope_factor

    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        """
        Computes the correction dimension for a given number of rotations in the rotary positional embedding.

        Args:
            num_rotations (float): Number of rotations to compute the correction for.
            dim (int): Dimensionality of the embedding space.
            base (float): Base value for the exponential computation.
            max_seq_len (int): Maximum sequence length.

        Returns:
            float: The correction dimension based on the input parameters.
        """
        # 函数功能：按序列长度为max_seq_len，返回在哪个维度索引处，正好旋转num_rotations圈
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        """
        Computes the range of correction dimensions for rotary positional embeddings.

        Args:
            low_rot (float): Lower bound for the number of rotations.
            high_rot (float): Upper bound for the number of rotations.
            dim (int): Dimensionality of the embedding space.
            base (float): Base value for the exponential computation.
            max_seq_len (int): Maximum sequence length.

        Returns:
            Tuple[int, int]: The range of correction dimensions (low, high), clamped to valid indices.
        """
        # math.floor返回不大于给定数值的最大整数。例如：math.floor(3.7) = 3
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        # math.ceil返回不小于给定数值的最小整数。例如：math.ceil(3.2) = 4
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim-1)

    def linear_ramp_factor(min, max, dim):
        """
        Computes a linear ramp function used to smooth values between a minimum and maximum range.

        Args:
            min (float): Minimum value for the ramp function.
            max (float): Maximum value for the ramp function.
            dim (int): Dimensionality of the ramp tensor.

        Returns:
            torch.Tensor: A tensor of shape (dim,) with values linearly interpolated between 0 and 1,
                clamped to the range [0, 1].
        """
        if min == max:
            max += 0.001
        # 传入的dim已经除以2了
        # 创建一个从0到dim-1的向量
        # 减去min值，使得索引为min的位置值变为0
        # 除以(max - min)进行归一化，使得索引为max的位置值变为1
        # 这样索引在min到max之间的位置会有一个从0到1的线性变化
        linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
        # 使用torch.clamp将所有值限制在0到1范围内
        # 索引小于min的位置：值为0
        # 索引大于max的位置：值为1
        # 索引在min和max之间：线性过渡从0到1
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func

    # freqs表示一个词本身的64维位置向量的旋转频率。在同一句话里，不同位置的token的freqs是一样的。
    # freqs中不同下标的维度旋转频率快慢，下标越小对应元素值越大，旋转越快。
    # 一句话中，不同位置token的位置差异，在下面的变量t中体现。
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    # 这个if分支是推理时的外推逻辑。original_seq_len是训练时的句长，如果推理时超出，说明需要外推
    if seqlen > args.original_seq_len:
        """
        外推的目的：RoPE 的旋转频率（freqs）是基于训练时的最大序列长度（original_seq_len）设计的。
        当推理时的序列长度（seqlen）超过 original_seq_len 时，某些维度的旋转角度会超过2π的整数倍，导致对长序列的建模能力减弱。
        原因是pos靠前的位置是高频维度，旋转更快，可能已经旋转很多圈了，位置信息丢失。
        """
        # low是旋转beta_fast(32)圈的位置；high是旋转beta_slow(1)圈的位置
        # 注意旋转速度快的下标是靠近0的，旋转速度慢的下标是远离0的
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, args.original_seq_len)
        # linear_ramp_factor的返回结果是一个分段函数，在low和high之间做[0, 1]线性插值，小于low为0，大于high为1
        # smooth就变成了在low和high之间做[1, 0]的线性插值，小于low为1，大于high为0
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        # 在low和high之间，smooth从1线性过渡到0，freqs从freqs线性过渡到freqs / factor。线性指的是按维度下标，不是freqs的值
        # 小于low的位置smooth为1，freqs = freqs * smooth，即freqs不变
        # 大于high的位置smooth为0，freqs = freqs / factor，即进行了固定比例的缩放
        # [0, low)：套圈太多，位置信息视为已经丢失，不做处理
        # [low, high]：线性插值，逐步过渡
        # [high, n)：表达长程依赖，需要校正，按固定比例缩放
        """
        下标:    0         low         high       dim/2
                |-----------|-----------|-----------|
        旋转圈数:  32圈+        32圈→1圈       1圈
        处理方式:  不变         线性插值       固定缩放
        smooth:    1           1→0            0
        """
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    # t是token的位置数组，表示词与词之间在句子中的位置差异。
    t = torch.arange(seqlen)
    # 外积运算的作用是：给每个t分配一样的freqs，即实现公式中的 m * θ
    # freqs变成一个seqlen*(dim/2)的张量
    # 外积之后，freqs已经不是频率了，t * freqs后就是不同位置token每个下标的维度的旋转角度
    freqs = torch.outer(t, freqs)
    # polar函数接收模长和相位角，通过欧拉公式，e^(iθ) = cos(θ) + i*sin(θ) 将极坐标转换为复数形式
    # 上一行公式里的θ，在这里就是t和freqs外积的结果，即函数一开始注释里面说的m * θ
    # freqs_cis的形状是[seqlen, qk_rope_head_dim / 2]，即[512, 16]，复数被视为单元素，所以是二维的
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    """
    这里解释一下极坐标和用二维旋转矩阵实现的等价性：
    freqs_cis的形式：cos(θ) + i*sin(θ)
    MLA内q的rope部分的词嵌入的形式：q0 + i*q1
    二者的复数乘积结果，与二维位置矩阵直接与(q0, q1)内积结果是一致的。
    precompute_freqs_cis实现了RoPE的绝对位置编码。复数性质使得RoPE又具有相对一致性，这就是牛逼之处。
    """
    # 如果指定了设备，则将结果移动到该设备上
    if device is not None:
        freqs_cis = freqs_cis.to(device)
    return freqs_cis


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor: # OK
    """
    Applies rotary positional embeddings to the input tensor.

    Args:
        x (torch.Tensor): Input tensor with positional embeddings to be applied.
        freqs_cis (torch.Tensor): Precomputed complex exponential values for positional embeddings.

    Returns:
        torch.Tensor: Tensor with rotary embeddings applied.
    """
    # x是q_pe或者k_pe
    # 【q_pe形状】：[b, s, h, qk_rope_head_dim]
    # 【k_pe形状】：[b, t, 1, qk_rope_head_dim]
    dtype = x.dtype
    # 举个例子，x形状是[32, 512, 8, 32]，分别是batch_size, seq_len, n_heads, qk_rope_head_dim。
    # 先将x最后一维两两一组，增加一个维度，形状变为[32, 512, 8, 16, 2]。
    # 再转换为复数形式，转换之后的形状为[32, 512, 8, 16]，复数视作了单元素。
    x = torch.view_as_complex(x.float().view(*x.shape[:-1], -1, 2))
    # freqs_cis的形状是[seqlen, qk_rope_head_dim / 2]，即[512, 16]，复数形式。
    # freqs_cis的形状调整为[1, 512, 1, 16]，从而与x进行内积。
    # freqs_cis视为某个词向量的某个特征的位置嵌入，每个头视为不同语义，因此每个头嵌入的位置信息是一样的。
    freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    # 这里的*运算是复数相乘：(q0 + q1*i) × (Rm_0 + Rm_1*i)，等价于常见的二维旋转矩阵对(q0, q1)做线性变换。
    # 两者在seq_len和最后一维匹配，batch_size和n_heads自动通过1进行广播。
    # 得到的结果会自动扩展维度和x相同，实现对每个batch、每个head都乘上相同的rope位置编码。
    y = torch.view_as_real(x * freqs_cis).flatten(3)
    # y的形状变回[32, 512, 8, 32]，跟入参x的形状一样
    return y.to(dtype)


class MLA(nn.Module): # OK
    """
    Multi-Head Latent Attention (MLA) Layer.

    Attributes:
        dim (int): Dimensionality of the input features.
        n_heads (int): Number of attention heads.
        n_local_heads (int): Number of local attention heads for distributed systems.
        q_lora_rank (int): Rank for low-rank query projection.
        kv_lora_rank (int): Rank for low-rank key/value projection.
        qk_nope_head_dim (int): Dimensionality of non-positional query/key projections.
        qk_rope_head_dim (int): Dimensionality of rotary-positional query/key projections.
        qk_head_dim (int): Total dimensionality of query/key projections.
        v_head_dim (int): Dimensionality of value projections.
        softmax_scale (float): Scaling factor for softmax in attention computation.
    """
    """
        维度字母含义说明：
        b: batch_size
        s: seq_len(query)
        t: seq_len(key)(训练时和s相等，推理时不相等)
        h: n_local_heads
        d: qk_head_dim(qk_nope_head_dim + qk_rope_head_dim，注意d和dim不一样)
    """
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.n_local_heads = args.n_heads // world_size

        # 仅用于LoRA微调阶段，预训练阶段q_lora_rank为0
        self.q_lora_rank = args.q_lora_rank

        # kv_lora_rank 是MLA的核心特性，将Key和Value压缩到低秩空间，预训练阶段就可以使用。
        # +------------------+------------------------+-------------------+
        # | 对比项            | 传统 MHA               | MLA 压缩后        |
        # +------------------+------------------------+-------------------+
        # | KV 维度          | n_heads×kv_head_dim    | kv_lora_rank      |
        # |                  | = 16×128 = 2048        | = 512             |
        # +------------------+------------------------+-------------------+
        # 显存节省：2048 → 512，降低约 75%
        self.kv_lora_rank = args.kv_lora_rank

        # deepseek-v3官方代码默认词向量的嵌入维度dim，dim = n_heads × qk_nope_head_dim
        # 而qk_rope_head_dim这部分维度是通过wq投影出来的，我的理解是wq负责从原始语义中剥离位置特征出来做rope
        self.qk_nope_head_dim = args.qk_nope_head_dim
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.qk_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim

        # v不需要位置信息。位置信息的目的是让模型能够感知token间的相对顺序或绝对位置，正确建模序列中的依赖关系。
        # 例如，距离近的词可能关系更紧密，或者某些语法结构依赖于位置。
        # 由于这种依赖关系体现在“哪些token应该被关注”上，而“关注与否”正是由Q和K的交互决定的，因此位置信息应该影响Q和K的表示。
        # 以上是大模型对于v为什么不需要专门的位置向量的解释，对于QKV的含义我个人觉得抽象程度还是非常高的，不知道其他朋友如何给QKV下定义。
        self.v_head_dim = args.v_head_dim

        # 注意力权重的dropout率，对注意力分数进行Softmax归一化之后、与Value矩阵相乘之前添加Dropout。它会随机丢弃一些注意力头中的特定连接，防止注意力机制过度依赖于某些特定的上下文位置导致过拟合。
        self.attention_dropout = nn.Dropout(args.attention_dropout)

        # 预训练阶段q_lora_rank为0，q_lora_rank用于具体领域的微调阶段压缩query参数量。
        if self.q_lora_rank == 0:
            # wq是列并行，假如2个GPU，则每个GPU处理一半的头。在self.wo中进行了合并。
            # 注意qk_head_dim对比词嵌入向量的维度多了rope的维度，即进行了更详细的特征分离。
            # 这与wq的传统功能不冲突，就是在做特征提取，而且此处还不知道有多少个特征，特征也不存在顺序，默认位置信息在最后也合理，只要训练过程给一个方向即可。
            # 因此在理解rope部分时，要意识到64维的位置特征是从词向量中扩展维度后分离出来的，即来源于语义本身。
            # 这也引出了根本性的问题：除了位置特征外，究竟还有多少个特征？每种特征都是线性提取合理吗？每种特征还需要特殊处理吗？留待探索。
            self.wq = ColumnParallelLinear(self.dim, self.n_heads * self.qk_head_dim)
        else:
            # LoRA微调模式，微调时需要初始化wq_a和wq_b
            self.wq_a = Linear(self.dim, self.q_lora_rank)
            self.q_norm = RMSNorm(self.q_lora_rank)
            self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.qk_head_dim)
        # wkv_a没有做并行，因为kv_lora_rank可以显著降低参数量。
        self.wkv_a = Linear(self.dim, self.kv_lora_rank + self.qk_rope_head_dim)
        # RMSNorm过均方根(RMS)缩放保持特征尺度一致，解决深度神经网络的训练不稳定的问题。
        self.kv_norm = RMSNorm(self.kv_lora_rank)
        # wkv_b是列并行，形状是[kv_lora_rank, n_heads * (qk_nope_head_dim + v_head_dim)]。
        # 我理解为wkv_a对kv进行特征压缩，wkv_b进行解压，kv_cache存储的是压缩后的结果，从而节省缓存空间。
        self.wkv_b = ColumnParallelLinear(self.kv_lora_rank, self.n_heads * (self.qk_nope_head_dim + self.v_head_dim))
        # wo内部进行了all_reduce操作，将不同GPU的输出结果进行合并。
        self.wo = RowParallelLinear(self.n_heads * self.v_head_dim, self.dim)
        # softmax_scale是qk_head_dim的平方根取倒数，用来归一化注意力分数。
        self.softmax_scale = self.qk_head_dim ** -0.5
        self.attn_impl = args.attn_impl

        if args.max_seq_len > args.original_seq_len: 
            # 当RoPE要扩展到更长序列时，即precompute_freqs_cis中外推的分支。
            # 不同位置的向量在高维空间中变得“相似”(夹角θ趋近于0)，位置间的cosθ相近，softmax后点积结果的整体幅值会被“摊薄”变小。
            # 导致注意力分布过于均匀，失去“焦点”，所以引入注意力补偿机制，同时softmax对于输入进行了非线性放大，因此更大的数值更突出。
            # 这里引出一个问题，既然位置部分因为插值导致向量内积相近，位置部分不是应该单独放大吗？为什么forward中对nope部分也一起进行了放大?
            # 一种解释是当推理长度显著大于训练长度时，所有语义特征注意力都会更分散，因此非位置的语义特征本身也需要处理来增加差异性，因此一并放大。
            # 所以位置和非位置部分的特征放大比例应该一致还是不一致、应该是线性还是非线性放大，应该算是一个方向吧。
            mscale = 0.1 * args.mscale * math.log(args.rope_factor) + 1.0
            self.softmax_scale = self.softmax_scale * mscale * mscale

        if self.attn_impl == "naive":
            # 【k_cache形状】：[b, t, h, d]
            self.register_buffer("k_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.n_local_heads, self.qk_head_dim), persistent=False)
            # 【v_cache形状】：[b, t, h, v_head_dim]
            self.register_buffer("v_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.n_local_heads, self.v_head_dim), persistent=False)
        else:
            # 【kv_cache形状】：[b, t, kv_lora_rank]
            self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.kv_lora_rank), persistent=False)
            # 【pe_cache形状】：[b, t, qk_rope_head_dim]
            self.register_buffer("pe_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.qk_rope_head_dim), persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor]):
        """
        Forward pass for the Multi-Head Latent Attention (MLA) Layer.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, dim).
            start_pos (int): Starting position in the sequence for caching.
            freqs_cis (torch.Tensor): Precomputed complex exponential values for rotary embeddings.
            mask (Optional[torch.Tensor]): Mask tensor to exclude certain positions from attention.

        Returns:
            torch.Tensor: Output tensor with the same shape as the input.
        """

        # 预训练或首次推理时：start_pos=0，seqlen=输入问题的长度。
        # 后续推理时：start_pos=上次推理结束的位置+1，seqlen=generate输出端选择完之后新生成的token数(通常为1)。
        bsz, seqlen, _ = x.size()
        end_pos = start_pos + seqlen
        # 【x形状】：[b, s, dim]

        # q_lora_rank == 0表示预训练
        if self.q_lora_rank == 0:
            # wq投影后既包含语义特征也包含位置特征
            q = self.wq(x)
            # 【计算量】：2*b*s*d*(h*qk_head_dim)
        else:
            q = self.wq_b(self.q_norm(self.wq_a(x)))
        # 【q形状】：[b, s, h * d]
        
        # 把最后一维拆开，n_local_heads个头成为一个维度，每个头有qk_head_dim个维度
        q = q.view(bsz, seqlen, self.n_local_heads, self.qk_head_dim)
        # 【q形状】：[b, s, h, d]

        # 将q拆分为语义和位置两块内容，q_nope标识语义，q_pe标识位置，q_pe将与RoPE做位置融合
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        # 【q_nope形状】：[b, s, h, qk_nope_head_dim]
        # 【q_pe形状】：[b, s, h, qk_rope_head_dim]

        # 此时将位置信息融入
        q_pe = apply_rotary_emb(q_pe, freqs_cis)
        # 【q_pe形状】：[b, s, h, qk_rope_head_dim]

        # 预训练和推理都进行了kv压缩，跟naive和absorb也无关。naive和absorb只是在kv_cache的存储方式上有所区别。
        kv = self.wkv_a(x)
        # 【kv形状】：[b, t, kv_lora_rank + qk_rope_head_dim]
        # 【计算量】：2*b*s*d*(kv_lora_rank + qk_rope_head_dim)

        # 将kv拆分为语义和位置两块内容，kv_lora_rank标识语义，k_pe标识位置，k_pe将与RoPE做位置融合。
        kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        # 【kv形状】：[b, t, kv_lora_rank]
        # 【k_pe形状】：[b, t, qk_rope_head_dim]

        # k_pe是从kv分离而来，kv进行了压缩因此没有头数那一维，形状是[b, t, qk_rope_head_dim]。
        # unsqueeze(2)是在第2维(索引从0开始)插入新维度，变成[b, t, 1, qk_rope_head_dim]，apply_rotary_emb就能兼容q_pe和k_pe的处理。
        k_pe = apply_rotary_emb(k_pe.unsqueeze(2), freqs_cis)
        # 【k_pe形状】：[b, t, qk_rope_head_dim]

        # 至此总结一下naive和absorb的公共逻辑：
        # 1. q的生成：wq(x) -> 拆分为 q_nope(语义) + q_pe(位置) -> 对 q_pe 施加 RoPE
        # 2. kv的生成：wkv_a(x) -> 拆分为 kv(低秩语义) + k_pe(位置) -> 对 k_pe 施加 RoPE

        if self.attn_impl == "naive":
            # q拼接语义和位置
            q = torch.cat([q_nope, q_pe], dim=-1)
            # 【q形状】：[b, s, h, d]
            
            # 此时的kv已经剥离过位置了，只剩下语义部分，kv_norm不改变形状
            # wkv_b是列并行，wkv_b只包含语义信息的线性变换，输出形状是[kv_lora_rank, n_heads * (qk_nope_head_dim + v_head_dim)]
            # 如果wkv_a是压缩，那么wkv_b就像解压
            kv = self.wkv_b(self.kv_norm(kv))
            # 【kv形状】：[b, t, h * (qk_nope_head_dim + v_head_dim)]
            # 【计算量】：2*b*s*kv_lora_rank*n_heads*(qk_nope_head_dim+v_head_dim)
            # 为什么kv做了归一化而q没有做:
            # 1.kv低秩表示的稳定性风险更高，需通过标准化控制尺度
            # 2.kv将会缓存起来，后续推理持续使用，数值必须稳定
            # 3.q本身就是高维空间天然具有更强的特征表达能力，标准化可能破坏原始的特征分布，也可能影响和RoPE的融合

            kv = kv.view(bsz, seqlen, self.n_local_heads, self.qk_nope_head_dim + self.v_head_dim)
            # 【kv形状】：[b, t, h, qk_nope_head_dim + v_head_dim]

            # 分离k和v，k_nope仅包含k的语义，v仅包含v的语义
            k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
            # 【k_nope形状】：[b, t, h, qk_nope_head_dim]
            # 【v形状】：[b, t, h, v_head_dim]
            
            # expand后k_pe的形状是[b, t, h, qk_rope_head_dim]
            # k_nope的形状是[b, t, h, qk_nope_head_dim]
            k = torch.cat([k_nope, k_pe.expand(-1, -1, self.n_local_heads, -1)], dim=-1)
            # 【k形状】：[b, t, h, d]

            if self.training:
                # 【q形状】：[b, s, h, d]
                # 【k形状】：[b, t, h, d]
                # 自注意力训练时s和t相等，概念不同，s是query的句长，t是key的句长；推理时二者一般不相等
                # q中的某个词分为h个头，每个头都和k的每个词的同一位置的头(不同的头互不交叉)做内积，得到注意力分数scores
                # scores形状：[b, s, h, t]
                # scores元素的含义：q某个token中的某个头与k所有token对应位置的头的关联程度
                # softmax_scale是qk_head_dim的倒数开根号，用来归一化注意力分数
                # 一句话理解torch.einsum：先调整两个张量的形状，把要吸收的维度(输出中没有的)换到最里层，然后最里层做内积。
                scores = torch.einsum("bshd,bthd->bsht", q, k) * self.softmax_scale
                # 【scores形状】：[b, s, h, t]
                # 【计算量】：2*b*h*s*t*d
            else:
                self.k_cache[:bsz, start_pos:end_pos] = k
                self.v_cache[:bsz, start_pos:end_pos] = v
                # 本次进来的q与之前缓存的k做内积，得到注意力分数scores
                scores = torch.einsum("bshd,bthd->bsht", q, self.k_cache[:bsz, :end_pos]) * self.softmax_scale
                # 【scores形状】：[b, s, h, t]
                # 【计算量】：2*b*h*s*t*d
        else:
            # 获取列并行线性层self.wkv_b的权重，注意这里取的是weight，那我们下面就按weight的行列顺序来说明
            # 注意别把维度顺序搞反了，self.wkv_b入参是[in_features, out_features]，那么其weight的形状是[out_features, in_features]
            # 下面采用矩阵乘法的行列变换来解释，防止把内积和矩阵运算混淆导致搞不清维度变换的步骤
            wkv_b = self.wkv_b.weight
            # 【wkv_b形状】：[h * (qk_nope_head_dim + v_head_dim), kv_lora_rank]
            
            wkv_b = wkv_b.view(self.n_local_heads, -1, self.kv_lora_rank)
            # 【wkv_b形状】：[h, qk_nope_head_dim + v_head_dim, kv_lora_rank]

            # q_nope先和wkv_b做了运算，而不是kv先经过wkv_b解压。是因为kv_cache有缓存，所以只是一个计算顺序的调整
            # 与naive计算顺序的等价性说明(*是矩阵乘法，^T是矩阵转置)：
            # scores(naive) = q_nope * (kv * (wkv_b)^T)^T = q_nope * wkv_b * (kv)^T
            # 所以下一行计算的就是等号右边的(q_nope * wkv_b)
            # 注意这里对wkv_b截取了qk_nope_head_dim部分
            q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])
            # 【q_nope形状】：[b, s, h, kv_lora_rank]
            # 【计算量】：2*b*s*h*c*d
            
            # 将归一化后的kv(压缩过)语义张量缓存到kv_cache中，供后续推理使用
            self.kv_cache[:bsz, start_pos:end_pos] = self.kv_norm(kv)
            # 将位置编码信息k_pe缓存到pe_cache中
            # squeeze(2)移除冗余维度，因为位置编码对所有头都是一样的
            self.pe_cache[:bsz, start_pos:end_pos] = k_pe.squeeze(2)
            # self.softmax_scale的重要作用在__init__中已经说过
            scores = (torch.einsum("bshc,btc->bsht", q_nope, self.kv_cache[:bsz, :end_pos]) +
                      torch.einsum("bshr,btr->bsht", q_pe, self.pe_cache[:bsz, :end_pos])) * self.softmax_scale
            # 【计算量】：2*b*s*h*t*(c+r)
            # 计算量中b为什么不是平方：
            # 1.第1个batch的q只和第1个batch的k计算，batch之间完全独立、不交叉运算。其他自由维度同理。
            # 2.可以把自由维度理解为遍历，收缩维度才是做运算
            # 3.自由维度：输出里出现的维度；
            # 4.收缩维度：只在输入里有、输出里没有的维度
        # 【scores形状】：[b, s, h, t]
        if mask is not None:
            scores += mask.unsqueeze(1)
        scores = scores.softmax(dim=-1, dtype=torch.float32).type_as(x)
        scores = self.attention_dropout(scores)
        if self.attn_impl == "naive":
            if self.training:
                # scores形状为[b, s, n_local_heads, t]
                # v形状为[b, t, n_local_heads, v_head_dim]
                # scores元素的含义：q某个batch某个token某个头与K所有token对应头的相似度
                # scores和v要做的运算就是：
                # 1.scores是某个token与所有token的相似度，该token对所有token的V进行加权
                # 2.具体计算过程是b和h提出去，[s,t]和[t,d]做矩阵乘法运算
                # 3.[s,t]即某个token与所有token的相似度
                # 4.[t,d]即每个token的价值V
                # 5.运算结果维度是[s,d]，即d中每个元素都是所有V根据QK相似度加权得到的
                x = torch.einsum("bsht,bthd->bshd", scores, v)
            else:
                x = torch.einsum("bsht,bthd->bshd", scores, self.v_cache[:bsz, :end_pos])
            # 【计算量】：2*b*s*h*t*d
        else:
            x = torch.einsum("bsht,btc->bshc", scores, self.kv_cache[:bsz, :end_pos])
            # 【待补充】这里的kv_cache没有显示表达头之间的差异
            # 注意这里对wkv_b截取了v_head_dim部分
            x = torch.einsum("bshc,hdc->bshd", x, wkv_b[:, -self.v_head_dim:])
            # 【计算量】：2*b*s*h*c*(t + d)
        # 【x形状】：[b, s, h, v_head_dim]

        # flatten(2)把最后两维合并成一维，形状变为[b, s, h * v_head_dim]
        # wo的意义：整合多头输出，实现信息融合。还进行了all_reduce操作，合并不同GPU的结果。
        x = self.wo(x.flatten(2))
        # 【x形状】：[b, s, dim]
        return x


class MLP(nn.Module): # OK
    """
    Multi-Layer Perceptron (MLP) used as a feed-forward layer.

    Attributes:
        w1 (nn.Module): Linear layer for input-to-hidden transformation.
        w2 (nn.Module): Linear layer for hidden-to-output transformation.
        w3 (nn.Module): Additional linear layer for feature transformation.
    """
    def __init__(self, dim: int, inter_dim: int):
        """
        Initializes the MLP layer.

        Args:
            dim (int): Input and output dimensionality.
            inter_dim (int): Hidden layer dimensionality.
        """
        super().__init__()
        # 列并行切分inter_dim
        self.w1 = ColumnParallelLinear(dim, inter_dim)
        # 行并行切分inter_dim
        self.w2 = RowParallelLinear(inter_dim, dim)
        self.w3 = ColumnParallelLinear(dim, inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the MLP layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after MLP computation.
        """
        # silu(x) = x * sigmoid(x)
        # sigmoid(x) = 1 / (1 + e^{-x})
        # *是element-wise乘法，即对应位置相乘
        # w3是门控机制
        # silu是非线性激活函数，能使网络能拟合复杂函数。与w3(x)相乘，形成动态特征选择
        # 当 w1(x) > 0时，Sigmoid 输出接近 1，保留 w3(x)的特征。
        # 当 w1(x) < 0时，Sigmoid 输出接近 0，抑制 w3(x)的特征
        # ReLU在负区间梯度为0，可能导致神经元永久失效；SiLU 在负区间仍有小梯度
        # GELU需计算正态分布CDF，SiLU 仅需 Sigmoid 和乘法，速度更快。
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Gate(nn.Module): # OK
    """
    Gating mechanism for routing inputs in a mixture-of-experts (MoE) model.

    Attributes:
        dim (int): Dimensionality of input features.
        topk (int): Number of top experts activated for each input.
        n_groups (int): Number of groups for routing.
        topk_groups (int): Number of groups to route inputs to.
        score_func (str): Scoring function ('softmax' or 'sigmoid').
        route_scale (float): Scaling factor for routing weights.
        weight (torch.nn.Parameter): Learnable weights for the gate.
        bias (Optional[torch.nn.Parameter]): Optional bias term for the gate.
    """
    def __init__(self, args: ModelArgs):
        """
        Initializes the Gate module.

        Args:
            args (ModelArgs): Model arguments containing gating parameters.
        """
        super().__init__()
        self.dim = args.dim
        self.topk = args.n_activated_experts
        self.n_groups = args.n_expert_groups
        self.topk_groups = args.n_limited_groups
        self.score_func = args.score_func
        # route_scale是路由缩放因子，用于控制权重的强度，越大专家分化越快
        self.route_scale = args.route_scale
        # self.weight维度是[n_routed_experts, dim]，在forward中经过线性层时会转置后与输入做矩阵乘法
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        # 猜测：7168可能是经过实验验证的最佳维度阈值，模型足够大时，引入偏置能更好协调专家分工
        # 全零初始化可以用于预训练
        self.bias = nn.Parameter(torch.empty(args.n_routed_experts)) if self.dim == 7168 else None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for the gating mechanism.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Routing weights and selected expert indices.
        """
        # 【x的形状】：[b*s, dim]
        # 这一步通过将dim投影到n_routed_experts个专家上，得到每个专家的分数
        scores = linear(x, self.weight)
        # 【scores的形状】：[b*s, n_routed_experts]
        
        if self.score_func == "softmax":
            # softmax函数将分数转换为概率分布，概率分布的和为1
            scores = scores.softmax(dim=-1, dtype=torch.float32)
        else:
            # sigmoid函数将每个输入独立映射到(0,1)区间，概率分布的和通常不等于1
            scores = scores.sigmoid()

        # original_scores的用处是保留原始分数，不受偏置的影响
        original_scores = scores

        if self.bias is not None:
            scores = scores + self.bias
        if self.n_groups > 1:
            # 如果专家被分成多个组，才需要执行组级别的路由选择，即把n_routed_experts个专家分成n_groups组
            scores = scores.view(x.size(0), self.n_groups, -1)
            # 将分数张量重新调整为 [b*s, 组数, 每组专家数] 的三维张量
            
            if self.bias is None:
                # 若无偏置，每个组的分数取组内所有专家的最大分数
                # amax函数返回每组的最大分数，消除该维度
                group_scores = scores.amax(dim=-1)
            else:
                # 若有偏置，每个组的分数取组内得分最高的两个专家分数的总和
                # sum(dim=-1)会消除该维度
                group_scores = scores.topk(2, dim=-1)[0].sum(dim=-1)
            # group_scores的形状为[b*s, n_groups]
            
            # 选出得分最高的topk_groups个组的索引
            # 这些组内的专家才有机会被选中参与后续计算，未选中的组会被屏蔽
            indices = group_scores.topk(self.topk_groups, dim=-1)[1]
            
            # 至此，group_scores是组的分数，每组每个专家的原始分数仍在scores中
            # scores.new_ones用于创建一个新的张量，继承原张量的设备和数据类型
            # 创建掩码矩阵(形状同group_scores)：先全为True，然后将选中的组位置设为False
            # scatter_原地修改：在dim=1维度上，将indices指定位置的值设为False
            mask = scores.new_ones(x.size(0), self.n_groups, dtype=bool).scatter_(1, indices, False)
            # mask的形状为[b*s, n_groups]，未选中组的位置为False，选中组的位置为True
            
            # 将未选中组的所有专家分数设为负无穷(使其在softmax后概率接近0)
            # mask.unsqueeze(-1)后形状为[b*s, n_groups, 1]，masked_fill_将mask中为True的位置的值设为float("-inf")
            # flatten(1)将后两维合并成一维，形状变为[b*s, n_routed_experts]
            scores = scores.masked_fill_(mask.unsqueeze(-1), float("-inf")).flatten(1)
            # scores的形状为[b*s, n_routed_experts]，即scores的形状和一开始一样
            
        # topk(k, dim)功能：返回指定维度 dim上前 k大的元素及其索引
        # 如果开启了分组，scores中没有被选中的专家的分数是负无穷，而这一步是在取所有组所有专家的topk
        indices = torch.topk(scores, self.topk, dim=-1)[1]
        # indices的形状为[b*s, topk]

        # original_scores形状为[b*s, n_routed_experts]
        # indices形状为[b*s, topk]，包含每个token选择的topk个专家索引
        # gather操作沿dimension=1收集指定索引的值，结果weights形状为[b*s, topk]
        # 为什么使用original_scores而不是scores？
        # 二者差异是scores累加了偏置，目的是干预专家路由决策，直接使用scores计算weight会破坏原始激活得分的相对比例。
        weights = original_scores.gather(1, indices)
        # weights的形状为[b*s, topk]

        if self.score_func == "sigmoid":
            # 如果使用sigmoid作为评分函数，需要将权重归一化确保总和为1
            # sum(dim=-1)计算每行权重的总和，keepdim=True保留维度用于广播除法
            # 相当于实现了一个在选定专家上的softmax效果
            weights /= weights.sum(dim=-1, keepdim=True)
            # weights的形状为[b*s, topk]

        # 应用路由缩放因子，调整权重的数值范围
        weights *= self.route_scale

        # 返回专家权重和对应的专家索引，供MoE模块使用
        # 返回的weights的形状为[b*s, topk]，indices的形状为[b*s, topk]
        return weights.type_as(x), indices
       

class Expert(nn.Module): # OK
    """
    Expert layer for Mixture-of-Experts (MoE) models.

    Attributes:
        w1 (nn.Module): Linear layer for input-to-hidden transformation.
        w2 (nn.Module): Linear layer for hidden-to-output transformation.
        w3 (nn.Module): Additional linear layer for feature transformation.
    """
    def __init__(self, dim: int, inter_dim: int):
        """
        Initializes the Expert layer.

        Args:
            dim (int): Input and output dimensionality.
            inter_dim (int): Hidden layer dimensionality.
        """
        # expert和mlp的区别是expert没有做并行切分，因为专家的维度较小，除此之外结构完全一样
        super().__init__()
        self.w1 = Linear(dim, inter_dim)
        self.w2 = Linear(inter_dim, dim)
        self.w3 = Linear(dim, inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the Expert layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after expert computation.
        """
        # silu(x) = x * sigmoid(x)
        # sigmoid(x) = 1 / (1 + e^{-x})
        # *是element-wise乘法，即对应位置相乘
        # w3是门控机制
        # silu是非线性激活函数，能使网络能拟合复杂函数。与w3(x)相乘，形成动态特征选择
        # 当 w1(x) > 0时，Sigmoid 输出接近 1，保留 w3(x)的特征。
        # 当 w1(x) < 0时，Sigmoid 输出接近 0，抑制 w3(x)的特征
        # ReLU在负区间梯度为0，可能导致神经元永久失效；SiLU 在负区间仍有小梯度
        # GELU需计算正态分布CDF，SiLU 仅需 Sigmoid 和乘法，速度更快。
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
        # 【输出形状】：[b*s, dim]


class MoE(nn.Module): # OK
    """
    Mixture-of-Experts (MoE) module.

    Attributes:
        dim (int): Dimensionality of input features.
        n_routed_experts (int): Total number of experts in the model.
        n_local_experts (int): Number of experts handled locally in distributed systems.
        n_activated_experts (int): Number of experts activated for each input.
        gate (nn.Module): Gating mechanism to route inputs to experts.
        experts (nn.ModuleList): List of expert modules.
        shared_experts (nn.Module): Shared experts applied to all inputs.
    """
    def __init__(self, args: ModelArgs):
        """
        Initializes the MoE module.

        Args:
            args (ModelArgs): Model arguments containing MoE parameters.
        """
        super().__init__()
        self.dim = args.dim
        assert args.n_routed_experts % world_size == 0, f"Number of experts must be divisible by world size (world_size={world_size})"
        self.n_routed_experts = args.n_routed_experts
        self.n_local_experts = args.n_routed_experts // world_size
        self.n_activated_experts = args.n_activated_experts
        # 计算当前GPU负责的专家索引范围 [start, end)
        self.experts_start_idx = rank * self.n_local_experts
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
        self.gate = Gate(args)
        # 创建专家列表：只有当前GPU负责的索引范围内才创建真实专家实例，其他位置为None
        # 这种设计实现了专家的分布式存储，每个GPU只保存自己负责的专家
        self.experts = nn.ModuleList([Expert(args.dim, args.moe_inter_dim) if self.experts_start_idx <= i < self.experts_end_idx else None
                                      for i in range(self.n_routed_experts)])
        # 共享专家：所有输入都会经过这些专家，不参与路由选择
        # 共享专家的设计目标是让所有token都经过一组固定的专家处理，以增强模型的通用表征能力，所以隐藏维度是横向拼接的。
        self.shared_experts = MLP(args.dim, args.n_shared_experts * args.moe_inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the MoE module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after expert routing and computation.
        """
        # MoE的入参x = x + attention，形状为[b, s, dim]
        shape = x.size()
        
        # dim是一个token的维度，所以就是把样本中所有token平铺
        x = x.view(-1, self.dim)
        # x的形状为[b*s, dim]

        # gate的返回值形状是返回结果是[b*s, n_activated_experts]
        # weight是每个token激活的n_activated_experts个专家的分数，indices是这些专家在n_routed_experts个专家中的索引
        weights, indices = self.gate(x)
        # weights的形状为[b*s, n_activated_experts]，indices的形状为[b*s, n_activated_experts]

        # torch.zeros_like()会完全继承输入张量的数据类型（dtype）和设备（device），但是requires_grad=False
        # y用来记录所有token的专家输出，初始化为全0，下面x[idx]会把每个token的专家输出累加到y中，保证所有token都会处理
        y = torch.zeros_like(x)
        # y的形状为[b*s, dim]

        # indices.flatten()将其压平为一维向量，长度为[bs * n_activated_experts]，也就是把所有token的所有激活专家索引都平铺
        # torch.bincount()统计每个索引值出现的次数，例如counts[5]=42表示专家5被选择了42次
        # minlength=self.n_routed_experts确保输出长度至少为专家总数，不足部分用0填充。
        # counts列表中的每个元素表示对应索引的专家被选择的总次数，用于后续判断哪些专家需要进行计算
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        # counts的形状为[n_routed_experts]
        
        # 统计当前GPU上有多少个专家被激活（即至少被选择了一次）
        # 用于监控负载均衡情况或调试，可用于后续的负载均衡优化
        activated_experts_count = sum(1 for i in range(self.experts_start_idx, self.experts_end_idx) if counts[i] > 0)

        # 遍历当前rank负责的专家，如果该专家没有被选中，则跳过
        for i in range(self.experts_start_idx, self.experts_end_idx):
            if counts[i] == 0:
                continue
            # 获取第i个专家模型
            expert = self.experts[i]

            # torch.where()：返回满足条件的坐标
            # idx：行索引（对应 token 在 b*s 中的位置），用于定位所有激活了专家i的token的位置
            # top：列索引（对应在 n_activated_experts 个专家中的位置），在weights中每个token的专家i得分的索引
            idx, top = torch.where(indices == i)

            # 对选中的样本应用专家模型，并按相应权重加权
            # x[idx]提取激活过专家i的token，形状为[tokens_for_expert_i, dim]
            # weights[idx, top]提取这些token对应专家i的权重，形状为[tokens_for_expert_i]
            # None添加一个维度用于广播乘法，使权重适应专家输出的维度，即每个 token 的整个特征向量被乘以同一个标量权重
            # y[idx]使用 += 累加多个专家的输出，因为一个token可能被路由到多个专家
            y[idx] += expert(x[idx]) * weights[idx, top, None]

        # 边界情况处理：如果没有任何token被路由到当前GPU的专家（即y仍为全零）
        # 创建一个requires_grad=True的零张量以确保反向传播可以正常进行，印象里不加的话多卡场景如果某个GPU一个专家都没激活会导致all_reduce卡死
        if torch.all(y == 0):
            y = torch.zeros_like(x, requires_grad=True)

        # 计算共享专家的输出，应用于所有样本（无路由选择）
        # 共享专家是所有输入都会经过的固定专家，用于捕获通用特征
        # 入参x是注意力处理完的结果，是完整没有分片的，因此z不需要all_reduce
        z = self.shared_experts(x)

        # 在多GPU环境中，聚合所有设备上的专家输出
        if world_size > 1:
            # torch.cuda.synchronize()  # 显式同步
            y = all_reduce(y)
        # 将路由专家和共享专家的结果相加，并恢复原始张量形状
        # “相加操作保留了稀疏激活的动态性和共享专家的通用性，实验表明其效果优于拼接+投影”
        return (y + z).view(shape)
        # 【返回形状】：[b, s, dim]


class Block(nn.Module): # OK
    """
    Transformer block combining attention and feed-forward layers.

    Attributes:
        attn (nn.Module): Attention layer (MLA).
        ffn (nn.Module): Feed-forward network (MLP or MoE).
        attn_norm (nn.Module): Layer normalization for attention.
        ffn_norm (nn.Module): Layer normalization for feed-forward network.
    """
    def __init__(self, layer_id: int, args: ModelArgs):
        """
        Initializes the Transformer block.

        Args:
            layer_id (int): Layer index in the transformer.
            args (ModelArgs): Model arguments containing block parameters.
        """
        super().__init__()
        self.attn = MLA(args)
        # layer_id是从0开始的
        self.ffn = MLP(args.dim, args.inter_dim) if layer_id < args.n_dense_layers else MoE(args)
        self.attn_norm = RMSNorm(args.dim)
        self.ffn_norm = RMSNorm(args.dim)
        self.residual_dropout = nn.Dropout(args.residual_dropout)

    def forward(self, x: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass for the Transformer block.

        Args:
            x (torch.Tensor): Input tensor.
            start_pos (int): Starting position in the sequence.
            freqs_cis (torch.Tensor): Precomputed complex exponential values for rotary embeddings.
            mask (Optional[torch.Tensor]): Mask tensor to exclude certain positions from attention.

        Returns:
            torch.Tensor: Output tensor after block computation.
        """
        h_attn = self.attn(self.attn_norm(x), start_pos, freqs_cis, mask)
        # 【h_attn的形状】：[b, s, dim]
        # h_attn已经是多卡合并后的结果
        h_attn = self.residual_dropout(h_attn)
        # 残差连接
        x = x + h_attn
        h_ffn = self.ffn(self.ffn_norm(x))
        # 【h_ffn的形状】：[b, s, dim]
        h_ffn = self.residual_dropout(h_ffn)
        # 残差连接
        x = x + h_ffn
        return x


class Transformer(nn.Module):
    """
    Transformer model with positional embeddings, multiple layers, and output projection.

    Attributes:
        max_seq_len (int): Maximum sequence length for the transformer.
        embed (nn.Module): Embedding layer for input tokens.
        layers (torch.nn.ModuleList): List of transformer blocks.
        norm (nn.Module): Layer normalization applied after all blocks.
        head (nn.Module): Output projection layer mapping to vocabulary size.
        freqs_cis (torch.Tensor): Precomputed complex exponential values for rotary embeddings.
    """
    def __init__(self, args: ModelArgs):
        """
        Initializes the Transformer model.

        Args:
            args (ModelArgs): Model arguments containing transformer parameters.
        """
        global world_size, rank
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        Linear.dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
        super().__init__()
        self.max_seq_len = args.max_seq_len
        self.embed = ParallelEmbedding(args.vocab_size, args.dim)
        self.embed_dropout = nn.Dropout(args.embedding_dropout)
        self.layers = torch.nn.ModuleList()
        for layer_id in range(args.n_layers):
            self.layers.append(Block(layer_id, args))
        self.norm = RMSNorm(args.dim)
        self.head = ColumnParallelLinear(args.dim, args.vocab_size, dtype=torch.get_default_dtype())
        self.register_buffer("freqs_cis", precompute_freqs_cis(args), persistent=False)

    def forward(self, tokens: torch.Tensor, start_pos: int = 0):
        """
        Forward pass for the Transformer model.

        Args:
            tokens (torch.Tensor): Input tensor of token IDs with shape (batch_size, seq_len).
            start_pos (int, optional): Starting position in the sequence for rotary embeddings. Defaults to 0.

        Returns:
            torch.Tensor: Logits tensor of shape (batch_size, vocab_size).
        """
        # Logger(f"rank{rank}入参tokens为：{tokens[0]}")
        # from transformers import AutoTokenizer
        # self.tokenizer = AutoTokenizer.from_pretrained('./minimind_tokenizer')
        # Logger(f"rank{rank}入参tokens的文本为：{self.tokenizer.decode(tokens[0])}")
        seqlen = tokens.size(1)
        h = self.embed(tokens)
        h = self.embed_dropout(h)
        # freqs_cis入参的start_pos在推理时使用。推理时上下文已经占了一部分位置，不能从0开始。
        freqs_cis = self.freqs_cis[start_pos:start_pos+seqlen]
        mask = None
        if seqlen > 1:
            # 注意力掩码，对角线上方全是-inf，屏蔽未来信息
            mask = torch.full((seqlen, seqlen), float("-inf"), device=tokens.device).triu_(1)
        cnt = 0
        for layer in self.layers:
            h = layer(h, start_pos, freqs_cis, mask)
            cnt += 1
        if self.training:
            h = self.norm(h)
        else:
            h = self.norm(h)[:, -1]
        logits = self.head(h)
        if world_size > 1:
            all_logits = all_gather(logits)
            logits = torch.cat(all_logits, dim=-1)
        return logits


if __name__ == "__main__":
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    args = ModelArgs()
    x = torch.randint(0, args.vocab_size, (2, 128))
    model = Transformer(args)
    print(model(x).size())