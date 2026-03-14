import numpy as np
import torch
import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
# 透過 OpenAI API 來取得回覆
def get_response(client, text, prompt):
    completion = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.5,
        messages=[
            {
                "role": "system",
                "content": prompt
            },  # 提供 prompt
            {
                "role": "user",
                "content": text
            },  # Give the model 犯罪事實項
        ])
    return completion.choices[0].message.content  # 得到回覆


data_path = "C:\\Users\\ASUS\\Desktop\\College\\my_project\\士林地方檢察署" # 起訴書路徑
train_data_path = "C:\\Users\\ASUS\\Desktop\\College\\my_project\\train_data.json"
Year = ["107", "108", "109", "110", "111"]  # 年份
client = OpenAI(
    api_key=API_KEY
)
with open("C:\\Users\\ASUS\\Desktop\\College\\my_project\\record.json","r") as f:
    tmp = json.load(f)
    classification = tmp["classification"]
    way = tmp["way"]

system_prompt_type = f"""You are a helpful assistant for classifying fraud jurisprudence. Give what channels of fraud jurisprudence is the following crime_content related to: {classification}. If none, determine its fraud types only(e.g. 某某詐騙、某某詐騙、某某詐騙...). Don't response any other sentences. Answer the question and the type of fraud jurisprudence using Traditional Chinese."""
system_prompt_way = f"""你是一位專業的法律助手，擅長分析詐騙案件。根據以下提供的案例資料，請從中找出該詐騙案中詐騙者是透過何種管道對受害者進行詐騙的。請特別考慮以下常見的管道類型，並說明為何該管道會讓受害者上當：{way}
我需要使用你的回覆作為我訓練模型的一個feature，以下列範例格式輸出 電話、電子郵件、通訊軟體，若無特別管道，則輸出 無 ，不用提供解釋。"""
system_prompt_summary = """你是一名好用的法律助手，請根據我給你的犯罪事實或者證據，給出150字內的摘要，在提供證據的摘要時，不必提及法規，僅需就證據做出摘要，避免使用不必要的冗言贅字"""
with open(train_data_path, "r+", encoding="utf-8") as train_data_file:
    # Check if train_data.json is empty
    if os.path.getsize(train_data_path) != 0:
        train_data = json.load(train_data_file)  # train_data: 儲存訓練資料的地方
    else:
        train_data = {}
    for year in Year:  # Choose year

        folder_path = data_path + "\\" + year  # 資料夾路徑(年份)
        counting = 0  # 計算處理檔案數量

        for file in os.listdir(folder_path):
            if counting == 5000:
                break
            # check if file is a json file
            if file.endswith('.json'):
                judge_json = folder_path + '\\' + file  # 各個判例路徑
                try:
                    with open(judge_json,encoding="utf-8") as judge_f:  # judge_f: 各個判例檔案
                        data = json.load(judge_f)
                        if data["起訴書編號"][0] in train_data:
                                continue
                        crime_content = None  # 犯罪事實(末尾附表)項
                        if ("犯罪事實" in data) and ("證據與法條" in data) and ("所犯法條" in data):
                            
                            ################ 檢查需要的欄位是否存在與抓取 ################
                            tmp_dic = {}
                            tmp_dic["檔案名稱"] = file
                            tmp_dic["大標題"] = data["大標題"]
                            # 找法條
                            law_index = data["所犯法條"].find("中華民國刑法")
                            if law_index == -1:
                                continue
                            tmp_dic["所犯法條"] = data["所犯法條"][law_index:]
                            ################ 檢查需要的欄位是否存在與抓取 ################
                            print(file)
                            # 做出 crime_content
                            if isinstance(data['犯罪事實'], list):
                                crime_content = data['犯罪事實'][0]
                            else:
                                crime_content = data['犯罪事實']
                            if "末尾附表" in data:
                                crime_content = crime_content + "末尾附表: " + data["末尾附表"]

                            # 做出 fact_content/summary
                            fact_content = None
                            if len(data["證據與法條"]) == 1:
                                fact_content = data["證據與法條"][0]
                            elif len(data["證據與法條"]) > 1:
                                fact_content = data["證據與法條"][1:-1]
                            else:
                                continue
                            fact_content = " ".join(fact_content)
                            fact_content = fact_content.replace("\n", " ")
                            response_fact = get_response(client, fact_content,
                                                     system_prompt_summary)
                            response_fact = response_fact.replace("\n", " ")
                        
                            # 拿到 type
                            response_type = get_response(client, crime_content,
                                                     system_prompt_type)
                            response_type = response_type.split("、")
                            # print(f"Has finished one file with types: {response_type}")

                            # 檢查/加入新的 type
                            trash_type = [
                                "None", "詐欺", "詐欺罪", "某某詐騙", "酒駕", "毒品相關犯罪"
                            ]
                            for r in response_type:
                                if r in trash_type:
                                    response_type.remove(r)
                                if r not in classification and r not in trash_type:
                                    classification.append(r)
                                    with open("C:\\Users\\ASUS\\Desktop\\College\\my_project\\record.json","w") as f:
                                        json.dump({"classification": classification,"way": way},f,ensure_ascii=False,indent=4)
                                        print(f"A new type {r} has been added to classification")

                            # 拿到 way
                            response_way = get_response(client, crime_content,
                                                    system_prompt_way)
                            response_way = response_way.split("、")

                            # 檢查/加入新的 way
                            trash_way = []
                            for r in response_way:
                                if r in trash_way:
                                    response_way.remove(r)
                                if r not in way and r not in trash_way:
                                    way.append(r)
                                    with open("C:\\Users\\ASUS\\Desktop\\College\\my_project\\record.json","w") as f:
                                        json.dump({"classification": classification,"way": way},f,ensure_ascii=False,indent=4)
                                        print(f"A new way {r} has been added to way")       
                            # print(f"Has finished one file with way: {response_way}")
                        
                            # 生成犯罪事實摘要
                            response_summary = get_response(client, crime_content, system_prompt_summary)
                            # print(f"Has finished one file with summary: {response_summary}")
                        
                            # 將 GPT 生成的資料存入 train_data.json
                            tmp_dic["證據"] = response_fact  # 很低機率會抓到垃圾
                            tmp_dic["犯罪事實摘要"] = response_summary
                            tmp_dic["詐騙類型"] = response_type
                            tmp_dic["受害管道"] = response_way
                            train_data[data["起訴書編號"][0]] = tmp_dic
                            # print("Has appended one train data to train_data.json")
                        
                            # 案件數 +1
                            counting += 1
                            print(counting)
                            if counting % 50 == 0:
                                print("###################################################################")
                                print(f"Has finished {counting} files, saving data to train_data.json...")
                                with open(train_data_path, "w+", encoding="utf-8") as train_data_file:
                                    json.dump(train_data, train_data_file, ensure_ascii=False, indent=4)
                                print("###################################################################")
                                
                except Exception as exc:
                    print(exc)
                    print(exc)
                    continue
        with open(train_data_path, "w+", encoding="utf-8") as train_data_file:
            json.dump(train_data, train_data_file, ensure_ascii=False, indent=4)

with open(train_data_path, "w+", encoding="utf-8") as train_data_file:
    json.dump(train_data, train_data_file, ensure_ascii=False, indent=4)
