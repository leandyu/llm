# 句子和整篇文档嵌入
import torch
from sentence_transformers import SentenceTransformer

# 加载语言模型
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
# 将广西转换为文本嵌入
vector = model.encode("Best movie ever")
# 处理词元
# 经过Transformer（自注意力机制）处理后的上下文向量
# with torch.no_grad():  # 如果只做推理（不训练），可以禁用梯度计算
    #output1 = model(**tokens)[0]
print(vector.shape)


