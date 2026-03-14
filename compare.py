import hdbscan
import json
import os
from sklearn.metrics.pairwise import cosine_similarity
embedding_data_path = "C:\\Users\\ASUS\\Desktop\\College\\my_project\\embedding_data2.json"
counting = 0 # 計數器
# Filter data
with open(embedding_data_path, "r+", encoding='utf-8') as embedding_f:
    if os.path.getsize(embedding_data_path) != 0:
        embedding_data = json.load(embedding_f)
    
    # 先計算 HDBSCAN 做出的分類
    # case_name_file = []
    # case_law = []
    # case_evidence = []
    # case_fact = []
    
    # 做完會發現法條大家都差不多, 證據向量有些差異, 犯罪事實向量差異最大
    case_list = [] # 格式: [case, 檔案名稱, 所犯法條向量, 證據向量, 犯罪事實向量, 所犯法條向量的 label, 證據向量的 label, 犯罪事實向量的 label]
    for case in embedding_data:
        if "所犯法條向量" not in embedding_data[case] or "證據向量" not in embedding_data[case] or "犯罪事實向量" not in embedding_data[case]:
            continue
        if counting == 100:
            break
        case_list.append([case, embedding_data[case]["檔案名稱"], embedding_data[case]["所犯法條向量"], embedding_data[case]["證據向量"], embedding_data[case]["犯罪事實向量"]])
        # case_name_file.append([case, embedding_data[case]["檔案名稱"]]) # 紀錄對應的檔案名稱, 第幾號
        # case_law.append(embedding_data[case]["所犯法條向量"]) # 相對來說大家都一樣的
        # case_evidence.append(embedding_data[case]["證據向量"]) # 次要
        # case_fact.append(embedding_data[case]["犯罪事實向量"]) # 最重要(noise最大)
        counting += 1
    
    # 計算 hdbscan 之 labels
    cluster = hdbscan.HDBSCAN(min_cluster_size=2)
    
    # 法律向量
    law_features = [case[2] for case in case_list]
    clustering = cluster.fit(law_features)
    for i, label in enumerate(clustering.labels_):
        case_list[i].append(label)    
    
    # 證據向量
    evidence_features = [case[3] for case in case_list]
    clustering = cluster.fit(evidence_features)
    for i, label in enumerate(clustering.labels_):
        case_list[i].append(label)
    
    # 犯罪事實向量
    fact_features = [case[4] for case in case_list]
    clustering = cluster.fit(fact_features)
    for i, label in enumerate(clustering.labels_):
        case_list[i].append(label)    
    
    case_list_for_evidence = sorted(case_list, key=lambda x: x[6])
    case_list_for_fact = sorted(case_list, key=lambda x: x[7])
    # 開始計算 cosine similarity
    # similarity_law = cosine_similarity(case_law) # 測試之後發現每條法律 embedding 完, cosine similarity 接近0.99999
    # for i in range(len(similarity_law)):
    #     for j in range(len(similarity_law[i])):
    #         if similarity_law[i][j] <= 0.999999:
    #             print(similarity_law[i][j], end=' ')
    
    
    # 測試證據向量所形成的 cosine similarity, 抓取 0.5 <= similarity < 0.95 的值
    print("################################## Testing for evidence vector ##################################")
    similarity_evidence = cosine_similarity([case[3] for case in case_list_for_evidence])
    for i in range(len(similarity_evidence)):
        for j in range(len(similarity_evidence[i])):
            if similarity_evidence[i][j] >= 0.5 and similarity_evidence[i][j] < 0.95 and i != j:
                print(case_list_for_evidence[i][1], case_list_for_evidence[j][1], similarity_evidence[i][j], f"same label:{case_list_for_evidence[i][6] == case_list_for_evidence[j][6]}", end='\n')
    print("############################### End of testing for evidence vector ###############################\n\n")
    
    print("################################## Testing for fact vector ##################################")
    # 測試犯罪事實向量所形成的 cosine similarity, 抓取 0.5 <= similarity < 0.95 的值
    similarity_fact = cosine_similarity([case[4] for case in case_list_for_fact])
    for i in range(len(similarity_fact)):
        for j in range(len(similarity_fact[i])):
            if similarity_fact[i][j] >= 0.5 and similarity_fact[i][j] < 0.95 and i != j:
                print(case_list_for_fact[i][1], case_list_for_fact[j][1], similarity_fact[i][j], f"same label:{case_list_for_fact[i][7] == case_list_for_fact[j][7]}", end='\n')
    print("############################### End of testing for fact vector ###############################")
    # print(cluster.labels_)