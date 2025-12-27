# 词元嵌入
import torch
from transformers import AutoModel, AutoTokenizer
# 加载分词器
tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-base")
# 加载语言模型
model = AutoModel.from_pretrained("microsoft/deberta-v3-xsmall")
# 对句子进行分词
tokens = tokenizer('Hello world', return_tensors='pt')
# 处理词元
# 经过Transformer（自注意力机制）处理后的上下文向量
# with torch.no_grad():  # 如果只做推理（不训练），可以禁用梯度计算
    #output1 = model(**tokens)[0]
output1 = model(**tokens)[0]
print(output1.shape)
for token in tokens['input_ids'][0]:
    print(tokenizer.decode(token))
print("output1 - 经过Transformer后的向量化：\n ", output1)

# 纯向量化（嵌入层直接输出）
output2 = model.embeddings(tokens['input_ids'])
print("output2 - 纯向量化（嵌入层直接输出）: \n ", output2)

# 纯向量化（嵌入层直接输出, 无梯度计算）
output3 = model.embeddings.word_embeddings(tokens['input_ids'])
print("output3 - 纯向量化（嵌入层直接输出, 无梯度计算）: \n ", output3)

# # 检查模型模式 是否可用于训练
print(model.training)


# 模型处理流程 = """
# 输入: [CLS] Hello world [SEP]
#     ↓
# 嵌入层: 词元ID → 初始向量 (output2)
#     ↓
# Transformer层 × N: 自注意力 + 前馈网络
#     ↓
# 输出: 上下文感知的语义向量 (output)
# """

# 模型输出结果解释
# output3: 真正的纯词嵌入（EmbeddingBackward0）
# output2: 嵌入+LayerNorm处理（NativeLayerNormBackward0）
# output: 完整Transformer编码（NativeLayerNormBackward0）


# 输出结果
# torch.Size([1, 4, 384]) -- 我们可以将这个结果理解为 4 个词元，每个词元都嵌入到一个包含 384个值的向量中。
# [CLS]
# Hello
#  world
# [SEP]
# output1 - 经过Transformer后的向量化：
#   tensor([[[-3.4816,  0.0861, -0.1819,  ..., -0.0612, -0.3911,  0.3017],
#          [ 0.1898,  0.3208, -0.2315,  ...,  0.3714,  0.2478,  0.8048],
#          [ 0.2071,  0.5036, -0.0485,  ...,  1.2175, -0.2292,  0.8582],
#          [-3.4278,  0.0645, -0.1427,  ...,  0.0658, -0.4367,  0.3834]]],
#        grad_fn=<NativeLayerNormBackward0>)
# output2 - 纯向量化（嵌入层直接输出）:
#   tensor([[[ 0.0568, -0.2306,  0.1398,  ...,  0.1697,  0.2125,  0.2029],
#          [ 0.1950,  0.5079,  0.0545,  ...,  0.2287, -0.5889, -0.8716],
#          [-0.0017,  0.8371,  0.5261,  ...,  0.2518,  0.8387, -0.4206],
#          [ 0.0621, -0.1248,  0.0603,  ...,  0.1882,  0.2811, -0.0068]]],
#        grad_fn=<NativeLayerNormBackward0>)
# output3 - 纯向量化（嵌入层直接输出, 无梯度计算）:
#   tensor([[[-0.0026, -0.1388,  0.0508,  ..., -0.0087,  0.0322,  0.0232],
#          [ 0.0034,  0.0236,  0.0094,  ..., -0.0427, -0.3130, -0.4189],
#          [-0.0857,  0.1823,  0.2125,  ..., -0.0350,  0.2754, -0.2603],
#          [ 0.0107, -0.0762,  0.0378,  ...,  0.0082,  0.0482, -0.0036]]],
#        grad_fn=<EmbeddingBackward0>)


# 查看Transformer层的具体操作
print("=== DeBERTa架构分析 ===")


def analyze_deberta_safely(model, tokens):
    print("1. 分析嵌入层结构...")
    print(f"嵌入层类型: {type(model.embeddings)}")

    # 检查嵌入层组件
    if hasattr(model.embeddings, 'word_embeddings'):
        print("✓ 包含词嵌入层")

    if hasattr(model.embeddings, 'LayerNorm'):
        print("✓ 包含LayerNorm")

    if hasattr(model.embeddings, 'dropout'):
        print("✓ 包含Dropout")

    print(f"位置编码: {model.embeddings.position_embeddings}")

    print("\n2. 逐步分析嵌入流程...")

    # 确保模型在训练模式
    model.train()

    # A. 纯词嵌入
    with torch.no_grad():
        word_embeds = model.embeddings.word_embeddings(tokens['input_ids'])
        print(f"A. 纯词嵌入 - shape: {word_embeds.shape}")

    # B. 完整嵌入层输出 (包含所有处理)
    full_embeds = model.embeddings(tokens['input_ids'])
    print(f"B. 完整嵌入输出 - grad_fn: {full_embeds.grad_fn}")
    print(f"   shape: {full_embeds.shape}")

    print("\n3. 分析Transformer层结构...")
    first_layer = model.encoder.layer[0]
    print(f"层类型: {type(first_layer)}")

    # 检查层内组件
    layer_components = [
        'attention', 'intermediate', 'output'
    ]

    for comp in layer_components:
        if hasattr(first_layer, comp):
            print(f"✓ 包含 {comp}")

    return full_embeds


embeddings_output = analyze_deberta_safely(model, tokens)