import os
import json
import string
import jieba
import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import WordPunctTokenizer
from opencc import OpenCC
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
cc = OpenCC('s2tw')
stopwordsT = [cc.convert(word) for word in stopwords.words('chinese')] # 繁體中文版的 stopwords
punc = ["。", ",", "，", ":","(", ")", "【", "】", "「", "」", "、", "）", "（",'；','，','。','！','：','「','」','…','、','？','【','】','.',':','?',';','!','~','`','+','-','<','>','/','[',']','{','}',"'",'"']

def get_clean_words(text): # delete stopwords and tokenize
    text = [word for word in jieba.cut(text) if word not in punc]
    text = [word for word in text if word not in stopwordsT]
    return text

def get_embedding(text, client):
    response = client.embeddings.create(
        input = text,
        model = "text-embedding-3-small"
    )
    return response.data[0].embedding

counting = 0 # 計數器


#設定路徑
train_data_path = "C:\\Users\\ASUS\\Desktop\\College\\my_project\\train_data.json"
test_data_path = "C:\\Users\\ASUS\\Desktop\\College\\my_project\\test_data.json"
embedding_data_path = "C:\\Users\\ASUS\\Desktop\\College\\my_project\\embedding_data.json"
client = client = OpenAI(
    api_key=API_KEY
)

# 開始 embedding
with open(train_data_path, "r+", encoding='utf-8') as train_f:
    with open(embedding_data_path, "r+", encoding='utf-8') as embedding_f:
        
        # 避免資料不存在
        if os.path.getsize(embedding_data_path) != 0:
            embedding_data = json.load(embedding_f)
        else:
            embedding_data = {}
        
        # 讀取訓練資料(尚未 embedding)    
        data = json.load(train_f)
        for case in data:
            if case in embedding_data:
                continue
            if counting == 100:
                break
            
            # 設置基本資料
            tmp = {}
            tmp["檔案名稱"] = data[case]["檔案名稱"]
            tmp["大標題"] = data[case]["大標題"]
            tmp["所犯法條向量"] = get_embedding(get_clean_words(data[case]["所犯法條"]), client)
            tmp["證據向量"] = get_embedding(get_clean_words(data[case]["證據"]), client)
            tmp["犯罪事實向量"] = get_embedding(get_clean_words(data[case]["犯罪事實摘要"]), client)
            
            # 計算詐騙類型向量，取平均，不用 concatenate
            type_embedding_list = []
            for type in data[case]["詐騙類型"]:
                type_embedding_list.append(get_embedding(type, client))
            tmp["詐騙類型向量"] = np.mean(type_embedding_list, axis=0).tolist()
            
            # 計算受害管道向量，一樣取平均
            way_embedding_list = []
            for way in data[case]["受害管道"]:
                way_embedding_list.append(get_embedding(way, client))
            tmp["受害管道向量"] = np.mean(way_embedding_list, axis=0).tolist()
            
            # 寫入 embedding_data
            embedding_data[case] = tmp
            
            # 開始 embedding
            counting += 1
            print(counting)
        with open(embedding_data_path, "w+", encoding='utf-8') as embedding_f:
            json.dump(embedding_data, embedding_f, ensure_ascii=False, indent=4)
            
        
