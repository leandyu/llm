import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# 检查可用设备
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"使用设备: {device}")

# 加载模型和分词器
tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/Phi-3-mini-4k-instruct",
    device_map=device,
    torch_dtype="auto",
    trust_remote_code=True,
)

# ============ 新增的打印信息代码 ============

print("\n" + "="*60)
print("模型结构信息:")
print("="*60)

# 1. 打印完整模型结构（就是你想要的那种格式）
print("\n--- 完整模型结构 ---")
print(model)

print("\n" + "="*60)
print("详细层信息:")
print("="*60)

# 2. 打印模型参数统计
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n--- 参数统计 ---")
print(f"总参数量: {total_params:,}")
print(f"可训练参数量: {trainable_params:,}")
print(f"模型大小: {total_params * 4 / 1024**3:.2f} GB (FP32)")

# 3. 打印各层详细信息
print(f"\n--- 各层详细信息 ---")
for name, module in model.named_modules():
    if len(list(module.children())) == 0:  # 只打印叶子模块
        num_params = sum(p.numel() for p in module.parameters())
        if num_params > 0:
            print(f"{name}: {module.__class__.__name__}")
            print(f"  参数数量: {num_params:,}")
            # 打印线性层的输入输出特征
            if isinstance(module, torch.nn.Linear):
                print(f"  输入特征: {module.in_features}")
                print(f"  输出特征: {module.out_features}")
                print(f"  是否有偏置: {module.bias is not None}")
            # 打印嵌入层信息
            elif isinstance(module, torch.nn.Embedding):
                print(f"  词汇表大小: {module.num_embeddings}")
                print(f"  嵌入维度: {module.embedding_dim}")
            print()

# 4. 打印设备信息
print(f"\n--- 设备分布 ---")
device_dict = {}
for name, param in model.named_parameters():
    device_type = str(param.device)
    device_dict[device_type] = device_dict.get(device_type, 0) + param.numel()

for device, params in device_dict.items():
    print(f"{device}: {params:,} 参数 ({params/total_params*100:.1f}%)")

# 5. 数据类型信息
print(f"\n--- 数据类型分布 ---")
dtype_dict = {}
for name, param in model.named_parameters():
    dtype = str(param.dtype)
    dtype_dict[dtype] = dtype_dict.get(dtype, 0) + param.numel()

for dtype, params in dtype_dict.items():
    print(f"{dtype}: {params:,} 参数 ({params/total_params*100:.1f}%)")

# ============ 原有的流水线代码 ============

# 创建流水线
generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    return_full_text=False,
    max_new_tokens=50,
    do_sample=False,
)

print("\n" + "="*60)
print("模型加载完成，可以开始生成文本!")
print("="*60)

# 测试生成
prompt = "Write an email apologizing to Sarah for the tragic gardening mishap. Explain how it happened."
print(f"\n测试提示: {prompt}")
result = generator(prompt)
print(f"生成结果: {result[0]['generated_text']}")


# --- 完整模型结构 ---
# Phi3ForCausalLM(
#   (model): Phi3Model(
#     (embed_tokens): Embedding(32064, 3072, padding_idx=32000)  --32064个词元，每个诩元的微号大小3072
#     (embed_dropout): Dropout(p=0.0, inplace=False)
#     (layers): ModuleList(
#         QKV投影：
#         输入：3,072维 → 输出：9,216维（3×3,072）
#         将输入同时投影为Query、Key、Value
#         输出投影：#
#         将注意力输出映射回3,072维
#         旋转位置编码：使用Rotary Position Embedding（RoPE）
#       (0-31): 32 x Phi3DecoderLayer(
#         (self_attn): Phi3Attention( -- 32层自注意力机制
#           (o_proj): Linear(in_features=3072, out_features=3072, bias=False)
#           (qkv_proj): Linear(in_features=3072, out_features=9216, bias=False)
#           (rotary_emb): Phi3RotaryEmbedding()
#         )
#           MLP前馈网络
#             门控机制：
#             输入：3,072维 → 输出：16,384维（2×8,192）
#             包含gate和up两个线性变换
#             下投影：8,192维 → 3,072维
#             激活函数：SiLU（Sigmoid Linear Unit）
#             扩展比例：8,192/3,072 ≈ 2.67倍（MLP中间层维度扩展）
#         (mlp): Phi3MLP(
#           (gate_up_proj): Linear(in_features=3072, out_features=16384, bias=False)
#           (down_proj): Linear(in_features=8192, out_features=3072, bias=False)
#           (activation_fn): SiLU()
#         )
#           层归一化
#             RMSNorm变体：Root Mean Square Normalization
#             位置：
#             注意力前归一化（Pre-LN）
#             MLP前归一化
#         (input_layernorm): Phi3RMSNorm()
#             残差连接后的Dropout：当前未启用
#         (resid_attn_dropout): Dropout(p=0.0, inplace=False)
#         (resid_mlp_dropout): Dropout(p=0.0, inplace=False)
#         (post_attention_layernorm): Phi3RMSNorm()
#       )
#     )
#     (norm): Phi3RMSNorm()
#   )
#   (lm_head): Linear(in_features=3072, out_features=32064, bias=False)
# )


######################################################################
# 为什么需要这么多层？——层次化特征学习
#
# 不同层的分工示例：
#
# 层数范围	主要学习内容	对应的人类思维
# 1-4层	词法、语法	识别单词、基本语法结构
# 5-12层	短语、简单语义	理解短语含义、简单逻辑
# 13-24层	句子级语义	把握句子完整含义、语气
# 25-32层	推理、世界知识	逻辑推理、知识应用、复杂理解

# # 伪代码展示层次化处理
# input_embedding = embed("The cat sat on the mat")
#
# # 第1层：关注局部模式
# layer1_out = 理解("cat"与"sat"的关系)  # 主谓关系
# # "cat" → 动物，单数；"sat" → 过去式，坐的动作
#
# # 第6层：理解短语结构
# layer6_out = 理解("sat on the mat"是完整动作)  # 介词短语修饰
# # "on the mat" → 位置信息
#
# # 第15层：句子级理解
# layer15_out = 理解("整个句子描述一个静态场景")
# # 时态：过去式；场景：室内/日常
#
# # 第28层：高级推理
# layer28_out = 可能推测("猫可能在休息或观察")
# # 基于"sat"的常识：坐姿通常表示休息

# Transformer的"思维链"可视化
#
# 想象处理句子："虽然下雨，但小明还是去公园玩了"
#
# 处理流程：
#
# text
# 第1-4层: 分词、词性标注
#     ↓
# 第5-8层: "虽然...但..." → 转折关系识别
#     ↓
# 第9-12层: "下雨" → 负面条件；"去公园玩" → 正面行动
#     ↓
# 第13-20层: 矛盾识别：通常下雨不出门 vs 小明出门了
#     ↓
# 第21-28层: 推断小明性格：可能喜欢户外/坚持计划
#     ↓
# 第29-32层: 完整理解：描述一个不顾天气坚持出行的人


# 总结
#
# 32层Decoder不是简单的重复，而是：
#
# 层次化抽象：从语法→语义→推理的渐进理解
# 计算必要性：深度比宽度更高效地学习复杂函数
# 工程最优解：在当前硬件约束下的最佳平衡点
# 残差连接保证：使深度训练成为可能
# 核心思想：
#
# "简单操作多次组合，可以产生无限复杂性"
# 就像26个字母→单词→句子→文章→文学
# 每层Transformer都是这个认知链条上的一环。
# 这种设计是深度学习多年的经验结晶，使得模型能从原始文本中自动学习到人类语言的多层次结构。



######################################################################
# 普通网络（无残差） = 严格接力教学
#
# text
# 第1位老师：讲加减法 → 学生必须**完全吸收**
# 第2位老师：讲乘除法 → 假设第1位没教好，第2位就难教
# ...
# 第32位老师：讲微积分 → 如果前面任何一位没教好，就彻底学不会
# 问题：只要中间一位老师教得不好，后面的老师就无法补救！
#
# 残差网络 = 老师团队协作+复习
#
# text
# 第1位老师：教加减法 → 学生记住笔记
# 第2位老师：讲乘除法时**先复习加减法** → "记得上次的加减法吗？我们在此基础上..."
# ...
# 第32位老师：讲微积分时**可以随时翻看第1课的笔记**
# 核心：每节课都保持基础内容，只添加新知识点


# 梯度流动 = 错题反馈的传递过程
#
# 无残差连接的情况：
#
# text
# 小学生做错微积分题 → 问第32位老师(微积分专家)
# 第32位老师：这题涉及积分 → 问第20位老师(积分老师)
# 第20位老师：这需要导数知识 → 问第10位老师(导数老师)
# 第10位老师：这需要乘法基础 → 问第1位老师(乘法老师)
# 第1位老师：等等，这需要加减法啊！
# 问题：反馈链太长，传到第1位老师时信息都失真了！
#
# 有残差连接的情况：
#
# text
# 小学生做错微积分题
# 反馈可以：
# 路径1：正常传递(第32→20→10→1位老师) ← 可能衰减
# 路径2：直接找第10位老师 ← 更快！
# 路径3：直接找第1位老师 ← "老师，我加减法可能有问题！"
# 结果：第1位老师立刻知道要补加减法！


# 关键点总结
#
# 概念	        通俗理解	            现实类比
# 输入x	        已有知识/基础	        小学毕业水平
# F(x)	        要学的新东西	        中学课程
# y = x + F(x)	在基础上增加	        小学+中学=中学毕业水平
# 梯度	        学习效果的反馈	    考试错题分析
# 梯度流动	    反馈的传递	        分析错题是乘法不会→找乘法老师
# 梯度消失	    反馈传不到源头	    错题分析在半路丢失
# 残差连接	    直达反馈通道	        可以直接找小学老师问


######################################################################

# qkv_proj：发散思维（创造多个专业视角）
#      ↓
# 注意力计算：专业分析（各视角独立工作）
#      ↓
# o_proj：收敛整合（融合专业意见，形成统一结论）

# 关键要点回顾
#
# 层	        输入→输出	    核心作用	                            类比
# qkv_proj	    3072→9216	    1. 创建Query、Key、Value三个视角
#                               2. 实现多头注意力拆分
#                               3. 一次性高效计算	                    制造多面镜
# o_proj	    3072→3072	    1. 融合多头注意力结果
#                               2. 特征空间变换
#                               3. 维度匹配残差连接	                合成全景图

# 输入特征（简化版）
# "猫":   [动物, 宠物, 四足, 会叫, ...]
# "坐":   [动作, 静态, 姿势, ...]
# "垫子": [家具, 柔软, 放置, ...]
#
# # 经过qkv_proj后：
# Query("猫"):   [查找: 谁在做什么动作?]
# Key("坐"):     [提供: 这是一个坐的动作]
# Value("坐"):   [详细: 坐是静态的、需要支撑...]
#
# Query("坐"):   [查找: 谁在做这个动作?]
# Key("猫"):     [提供: 这是一个动物]
# Value("猫"):   [详细: 猫是四足动物、宠物...]

# model.layers.0.self_attn.qkv_proj: Linear  -- 把输入特征"拆分"为Query、Key、Value三个视角  "同一个事物，从不同角度观察会得到不同信息"
#   参数数量: 28,311,552
#   输入特征: 3072
#   输出特征: 9216
#   是否有偏置: False
#
# model.layers.0.self_attn.o_proj: Linear  -- 把注意力结果"融合"回统一特征空间 "汇总各方意见，形成统一决策"
#   参数数量: 9,437,184
#   输入特征: 3072
#   输出特征: 3072
#   是否有偏置: False

#     灵感（3072维） → 头脑风暴（扩展至16384维） → 精炼修改（压缩回3072维）
#         ↑                    ↑                       ↑
#     输入特征        门控上投影+激活          下投影
#     原始剧本（3072字）                    ← 输入特征
#         ↓
#     导演的创意发挥（扩展为16384字的详细分镜） ← 门控上投影
#         - 门控：决定哪些场景重点拍摄
#         - 扩展：加入镜头语言、灯光设计等细节
#         ↓
#     剪辑成最终电影（压缩回3072字的精炼版本） ← 下投影
#         - 去除冗余镜头
#         - 保留关键情节
#     处理句子："The cat sat on the mat"
#     第1步：输入特征（3072维）
#     - token"cat"： [动物, 宠物, 四足, 毛茸茸...] (3072个特征)
#
#     第2步：门控上投影（扩展到8192维）
#     - 发现重要特征："动物性"权重=0.9，"颜色"权重=0.1
#     - 创建新特征："猫科动物行为模式"、"家养宠物习性"
#
#     第3步：下投影（压缩回3072维）
#     - 保留："猫的坐姿特征"权重高
#     - 丢弃："无关的颜色细节"权重低
#     - 融合："猫+坐+垫子" → "休息状态"
# model.layers.0.mlp.gate_up_proj: Linear -- 门控上投影层：把特征从"普通空间"映射到"高维创意空间"进行深度加工
#   参数数量: 50,331,648
#   输入特征: 3072
#   输出特征: 16384
#   是否有偏置: False
#
# model.layers.0.mlp.down_proj: Linear -- 把加工后的高级特征"翻译"回原空间，准备与其他信息融合
#   参数数量: 25,165,824
#   输入特征: 8192
#   输出特征: 3072
#   是否有偏置: False
#

# # 处理句子："The cat sat on the mat"
#
# # 第一层：input_layernorm之前
# 原始嵌入：
# "The": [0.1, 0.2, ...]      ← 语法标记
# "cat": [3.2, -1.5, ...]     ← 语义内容
# 数值不平衡！
#
# # input_layernorm之后：
# 所有token幅度标准化：
# "The": [0.05, 0.1, ...]     ← 保持相对关系
# "cat": [0.3, -0.15, ...]    ← 但幅度一致
#
# # 注意力计算后：
# 注意力聚焦
# "cat"
# 和
# "sat"
# 的关系：
# "cat"
# 特征被强化：[0.3, -0.15] → [1.2, -0.6]
#
# # 残差连接后：
# "cat": [0.05, 0.1] + [1.2, -0.6] = [1.25, -0.5]
# # 数值再次变得不稳定！
#
# # post_attention_layernorm：
# 重新归一化：[1.25, -0.5] → [0.25, -0.1]
# # 准备好进入MLP
# model.layers.0.input_layernorm: Phi3RMSNorm
#   参数数量: 3,072
#
# model.layers.0.post_attention_layernorm: Phi3RMSNorm
#   参数数量: 3,072
