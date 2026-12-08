import torch

with open("vscode_py\\llm\\data.txt", "r", encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)} #字 -> 索引
itos = {i: ch for i, ch in enumerate(chars)} #索引 -> 字


def encode(x):
    result = []
    for i in x:
        result.append(stoi[i])
    return result

def decode(x):
    result = []
    for i in x:
        result.append(itos[i])
    return ''.join(result)

data = torch.tensor(encode(text), dtype=torch.long)

train_data = data[:int(len(data) * 0.9)]
val_data = data[int(len(data) * 0.9):]







# --- 聊天機器人版 第 1 週自我驗收 (AI)---
print(f"總字數：{len(text)}，詞表大小 (vocab_size)：{vocab_size}")

# 測試多行對話的編碼與還原（確保換行符號沒有被弄丟）
sample = "問:你好\n答:"
# 防呆：先確認你的語料裡有出現這幾個字
assert all(c in text for c in sample), "你的語料裡缺少「問、答、：、\\n」或測試字元喔！"

encoded_sample = encode(sample)
decoded_sample = decode(encoded_sample)

assert decoded_sample == sample, "解碼後的對話跟原文不一樣！"
assert isinstance(train_data, torch.Tensor) and train_data.dtype == torch.long, "張量格式或型態不對！"
assert len(train_data) + len(val_data) == len(text), "90% / 10% 切分總長度不對！"

print("太棒了！你的聊天機器人資料管線已經通過第 1 週測試！")
