import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from transformers import BertTokenizer, BertModel
from openai import OpenAI
from dotenv import load_dotenv
import torch
import joblib  # 用於模型的儲存與載入
import hdbscan
import os
load_dotenv()  # 載入環境變數
API_KEY = os.getenv("API_KEY")
def vectorize_text_using_Tfidf(texts):
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)
    return X

def vectorize_text_using_BERT(texts):
    model_name = "bert-base-chinese"
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertModel.from_pretrained(model_name)
    features = []
    for text in texts:
        # 將文本轉換為 BERT 輸入格式
        inputs = tokenizer(text, return_tensors='pt', max_length=256, truncation=True, padding='max_length')
        with torch.no_grad():
            outputs = model(**inputs)
            # 使用 [CLS] 標記的嵌入向量作為文本的特徵表示
            cls_embedding = outputs.last_hidden_state[:, 0, :]
            features.append(cls_embedding.squeeze().numpy())
    return features

def vectorize_text_using_embeddings(texts):
    client = OpenAI(api_key=API_KEY)
    response = client.embeddings.create(
        input=texts,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

# 1. 假設我們有一組數據，其中包含案件的犯罪事實文本
crime_facts = [
    "嫌疑人利用電話進行詐騙，要求受害人轉帳。",
    "通過虛擬貨幣進行的金融詐騙，詐騙金額巨大。",
    "嫌疑人冒充身份，成功竊取受害人個人資料。",
    "網絡詐騙團夥利用釣魚網站來竊取用戶個人資料和金錢。",
    "詐騙分子以投資為名進行高利貸詐騙。"
]

# 2. 向量化犯罪事實文本
X = vectorize_text_using_Tfidf(crime_facts)

# 3. 將資料分為訓練集和測試集 (80%訓練, 20%測試)
X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

# 4. 檢查是否已有模型檔案
model_filename = 'hdbscan_model.pkl'
try:
    # 如果模型存在，則從本地載入模型
    clusterer = joblib.load(model_filename)
    print("已載入本地端儲存的模型。")
except FileNotFoundError:
    # 如果模型不存在，則訓練新的模型並儲存
    clusterer = hdbscan.HDBSCAN(min_cluster_size=2)
    clusterer.fit(X_train.toarray())
    # 儲存模型至本地端
    joblib.dump(clusterer, model_filename)
    print("模型已訓練並儲存在本地端。")

# 5. 使用測試集進行推薦（基於相似度）
# 假設選取測試集中的第一個案件作為查詢
query_vector = X_test[0].toarray()
similarity_scores = cosine_similarity(query_vector, X_train.toarray())

# 找出最相似的案件
similar_cases_indices = similarity_scores.argsort()[0][-3:]  # 推薦最相似的3個案件
print("推薦相似案件索引：", similar_cases_indices)
