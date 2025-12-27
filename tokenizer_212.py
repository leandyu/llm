# 分词
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 流行的方法包括字节对编码（BPE，byte pair encoding，广泛用于 GPT 模型）和 WordPiece（用于 BERT 模型）
# 词级词元   :Have the bards who preceded
# 子词级词元 :Have the bard s who preced ed
# 字符级词元 :Have the  -- 按字符分
# 字节级词元 ：01001000按二进制

# GPT-4 BPE(Byte Pair Encoding)分词
# Bert (WordPiece)


# 检查可用设备
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"使用设备: {device}")

# 加载模型及其分词器
model = AutoModelForCausalLM.from_pretrained(
"microsoft/Phi-3-mini-4k-instruct",
device_map=device,
torch_dtype="auto",
trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")

prompt = "Write an email apologizing to Sarah for the tragic gardening mishap.Explain how it happened.<|assistant|>"

# 对输入提示词进行分词
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
# 生成文本
generation_output = model.generate(
    input_ids=input_ids,
    max_new_tokens=100,
    # 如果不加这个，会出现幻觉，
    # 你的模型在生成完第一封邮件后，继续生成了新的指令。这是因为：
    # 没有设置停止条件
    # 模型把之前的输出当作新的输入
    # max_new_tokens=500 太长，模型"用完"了回复内容就开始自由发挥
    temperature=0.7,
    # 相关性控制三件套
    top_k=50,  # 限制候选词数量
    top_p=0.92,  # 动态词表裁剪
    typical_p=0.9,  # 保持典型性

    # 防重复
    repetition_penalty=1.15,
    no_repeat_ngram_size=4,

    # 停止条件
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.eos_token_id,
    early_stopping=True
)
# 打印输出
print(" --- 打印输出 ---")
print(tokenizer.decode(generation_output[0]))

# 打印每一个分词的文本
print(" --- 打印每一个分词的文本 ---")
for id in input_ids[0]:
    print(tokenizer.decode(id))

# 打印模型生成的词元
print(" --- 打印模型生成的词元 ---")
print(generation_output)

# 打印具体词元对应的文本
# 3323 - 词元ID
# Sub  - 词元
print(" --- 打印具体词元对应的文本 ---")
print(tokenizer.decode(3323))
print(tokenizer.decode(622))
print(tokenizer.decode([3323,622]))


# 打印前1000个词元和token对应表
print(" --- 打印前1000个词元和token对应表 ---")

from transformers import AutoTokenizer
import string

tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")

print(f"模型: Phi-3-mini-4k-instruct")
print(f"词表大小: {tokenizer.vocab_size}")
print(f"特殊token: {tokenizer.special_tokens_map}")
print("=" * 80)


def analyze_token(token_id, token_str):
    """分析token的类型和属性"""
    if token_str in tokenizer.all_special_tokens:
        return "特殊token"
    elif token_str.strip() == "":
        return "空白字符"
    elif len(token_str) == 1 and token_str in string.printable:
        return "可打印字符"
    elif token_str.startswith('▁'):  # 空格标记
        return "单词开头"
    elif token_str.isalpha():
        return "字母单词"
    elif token_str.isdigit():
        return "数字"
    elif any(c in token_str for c in string.punctuation):
        return "标点符号"
    else:
        return "其他"


print(f"{'Token ID':<8} {'Token内容':<30} {'长度':<6} {'类型':<12} {'Hex':<10}")
print("-" * 80)

for i in range(1000):
    try:
        token_str = tokenizer.decode([i])
        token_type = analyze_token(i, token_str)
        hex_repr = token_str.encode('utf-8').hex() if token_str else ""

        # 限制hex显示长度
        hex_display = hex_repr[:16] + "..." if len(hex_repr) > 16 else hex_repr

        print(f"{i:<8} {repr(token_str):<30} {len(token_str):<6} {token_type:<12} {hex_display:<10}")

    except Exception as e:
        print(f"{i:<8} <错误: {str(e)[:20]}>{' ':>38}")


# 测试覆盖率
print(" --- 测试覆盖率 ---")
# GPT-4	~100,000	多语言支持，较大的词表
# GPT-3	50,257	标准BPE词表
# GPT-2	50,257	与GPT-3相同
# LLaMA 2	32,000	优化的多语言词表
# LLaMA 1	32,000
# PaLM	256,000	非常大的多语言词表
# Claude	~100,000	类似GPT-4
# 开源模型
#
# 模型	词表大小	说明
# Phi-3	32,064	与你用的模型一致
# Mistral 7B	32,000
# Qwen 1.5	151,851	中文为主的超大词表
# ChatGLM	130,528	中英双语
# Gemma	256,000	Google的多语言大词表
# 词汇级别 = {
#     "基础日常": "2,000-3,000词",
#     "流利交流": "5,000-10,000词",
#     "大学水平": "15,000-20,000词",
#     "母语成人": "20,000-35,000词",
#     "总英文词汇": "约170,000词（含专业术语）"
testVocab = [
    "apple",           # 常见词 -> ["apple"]
    "running",         # 常见词 -> ["running"]
    "unbelievable",    # 中等词 -> ["un", "believe", "able"]
    "electroencephalography",  # 专业词 -> 分解为多个子词
    "floccinaucinihilipilification"  # 超长词 -> 充分分解
]

for word in testVocab:
    tokens = tokenizer.tokenize(word)
    print(f"{word:30} -> {tokens} (使用{len(tokens)}个token)")