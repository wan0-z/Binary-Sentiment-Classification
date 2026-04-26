import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import re
import nltk
import torch
import torch.nn as nn
import random
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import Counter
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
def robust_clean_text(text):
    """
    更健壮的文本清洗：
    1. 保留情感符号（! ?）
    2. 处理HTML/URL
    3. 处理缩写和特殊字符
    """
    # 移除HTML标签
    text = re.sub(r'<[^>]+>', '', text)
    # 移除URL
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # 保留情感符号和基本标点
    text = re.sub(r"[^a-zA-Z0-9!?']", " ", text)
    # 处理缩写 (don't -> dont)
    text = re.sub(r"\'", "", text)
    # 统一小写
    text = text.lower()
    # 合并多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def advanced_lemmatization(text):
    """
    高级词形还原：
    1. 基于词性的还原（动词/名词）
    2. 保留否定词（not, no）
    3. 处理数字
    """
    keep_stopwords = {'not', 'no', 'very', 'too', 'but'}
    stop_words = set(stopwords.words('english')) - keep_stopwords
    lemmatizer = WordNetLemmatizer()
    
    tokens = text.split()
    processed = []
    
    for w in tokens:
        # 处理数字
        if w.isdigit():
            w = '<NUM>'
        # 词性感知还原
        pos = 'v' if w.endswith(('ing', 'ed')) else 'n'
        w = lemmatizer.lemmatize(w, pos=pos)
        # 过滤停用词和短词
        if w not in stop_words and len(w) > 2:
            processed.append(w)
    
    return " ".join(processed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.5
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),  # 增加dropout
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
    
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        return self.fc(lstm_out[:, -1, :])
    
saved_data = torch.load("imdb_processed.pth")
vocab = saved_data['vocab']
max_len = saved_data['max_len']
df = saved_data['df_processed']

model = SentimentLSTM(
    vocab_size=len(vocab),
    embedding_dim=128,  # 可以增大embedding维度
    hidden_dim=64
).to(device)

model.load_state_dict(torch.load("best_lstm_model_dynamic.pt"))

# 在测试集上评估

# 示例预测
def predict_sentiment(text, model, vocab, max_len):
    model.eval()
    # 预处理文本
    text = robust_clean_text(text)
    text = advanced_lemmatization(text)
    # 动态截断：保留开头和结尾
    tokens = text.split()
    if len(tokens) > max_len:
        head = tokens[:max_len//2]
        tail = tokens[-(max_len - len(head)):]
        tokens = head + tail
    # 编码
    encoded = [vocab.get(w, 1) for w in tokens]  # 1 是 <UNK>
    # 填充
    padded = encoded + [0] * (max_len - len(encoded))
    
    tensor = torch.LongTensor(padded).unsqueeze(0).to(device)
    with torch.no_grad():
        proba = model(tensor).item()
    return "Positive" if proba > 0.5 else "Negative", proba

# 测试样例
sample_text = input("Enter your review text: ")
sentiment, proba = predict_sentiment(sample_text, model, vocab, max_len)
print(f"\nSample Prediction: '{sample_text}'")
print(f"Predicted: {sentiment} (Confidence: {proba:.2f})")