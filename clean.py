import os
import json
def replace_type(type):
            x = type
            if '。' in x:
                x = x.replace('。', '')
            if x == '身分盜用':
                x = '身分盜用詐騙'
            if x == '假檢警詐騙':
                x = '警察詐騙'
            if x == '幫助洗錢':
                x = '洗錢詐騙'
            if x == '假客服詐騙':
                x = '客服詐騙'
            if x == '假中獎詐騙':
                x = '中獎詐騙'
            if x == '假投資詐騙':
                x = '投資詐騙'
            if x == '假檢警詐騙':
                x = '警察詐騙'
            if x == '假交友投資詐騙' or x == '假冒外國網友詐騙' or x == '假交友誘投資詐騙':
                x = '交友詐騙'
            if x == '假援交詐騙':
                x = '色情詐騙'
            if x == '偽造有價證券詐騙':
                x = '證券詐騙'
            if x == '購物詐欺':
                x = '購物詐騙'
            if x == '假投注詐騙':
                x = '投注詐騙'
            if x == '幫助洗錢詐騙':
                x = '洗錢詐騙'
            if x == '冒用公務員詐騙' or x == '冒用公務員名義詐騙':
                x = '公務員詐騙'
            if x == '非法執行醫療業務詐騙':
                x = '醫療詐騙'
            return x
def replace_way(type):
    x = type
    if x == '電話':
        x = '電話通話'
    if x == 'Line' or x == '即時通訊軟體' or x == '交友通訊軟體' or x == '網路通訊軟體' or x == 'LINE通訊軟體' or x == 'LINE':
        x = '通訊軟體'
    if x == 'Instagram社交軟體':
        x = '社交軟體'
    if x == '通訊軟體, 網站':
        x = '通訊軟體'
    if x == '網站':
        x = '網路'
    return x


train_data_path = "C:\\Users\\ASUS\\Desktop\\College\\my_project\\train_data.json"
record_path = "C:\\Users\\ASUS\\Desktop\\College\\my_project\\record.json"

with open(train_data_path, "r+") as train_f:
    train_data = json.load(train_f)
    trash_class = ["幫助詐欺詐騙", "詐欺詐騙", "詐欺取財詐騙", "侵占詐騙", "加重詐欺", "詐欺取財", 
                   "此內容不涉及詐騙類型", "此內容不涉及詐騙行為", "此事件不涉及任何詐騙類型",
                   "此事件不涉及詐騙犯罪", "通訊軟體詐騙", "詐欺案件", "毒品案件", "即時通訊軟體詐騙"
                   "詐欺取財詐騙", "假交友投資詐騙", "電子郵件詐騙。", "侵占詐騙。", "詐欺未遂",
                   "詐欺案件", "詐欺集團詐騙", "幫助詐欺取財詐騙", "加重詐欺取財詐騙", "加重詐欺取財",
                   "此事件不涉及詐騙類型", '幫助詐欺', '詐欺案件', '詐欺未遂', '此內容涉及詐騙類型：詐欺詐騙',
                   '商業詐騙', '詐欺得利', '即時通訊軟體詐騙', '傷害罪', '電話詐騙', '竊盜詐騙', '詐欺得利詐騙']
    for trash_type in trash_class:
        trash_type = trash_type.replace("。", "")
    # 刪除垃圾 type
    delete_list = []
    for case in train_data:
        # print(train_data[case]["詐騙類型"])
        for i, type in enumerate(train_data[case]["詐騙類型"]):
            x = type.replace("。", "")
            if x in trash_class:
                train_data[case]['詐騙類型'].remove(type)
                if len(train_data[case]['詐騙類型']) == 0:
                    delete_list.append(case)
                    continue
            else:
                train_data[case]['詐騙類型'][i] = replace_type(type)
    for delete in delete_list:
        del train_data[delete]
    
    # with open(train_data_path, "w") as train_f:
    #     json.dump(train_data, train_f, ensure_ascii=False, indent=4)
    
    # 重新命名 way
    for case in train_data:
        for i, way in enumerate(train_data[case]["受害管道"]):
            train_data[case]["受害管道"][i] = replace_way(way)
    
    with open(train_data_path, "w+") as train_f:
        json.dump(train_data, train_f, ensure_ascii=False, indent=4)
            
with open(record_path, "r+") as record_f:
    record = json.load(record_f)
    
    # 刪除垃圾 type(record.json裡的)
    delete_record_list = []
    for i, type in enumerate(record['classification']):
        x = type.replace("。", "")
        if x in trash_class:
            delete_record_list.append(type)
        record['classification'][i] = replace_type(record['classification'][i])
    for delete_type in delete_record_list:
        record['classification'].remove(delete_type)
    record['classification'] = list(set(record['classification'])) # Make each element unique

    # 重新命名 way(record.json裡的)
    for i, way in enumerate(range(len(record['way']))):
        record['way'][i] = replace_way(record['way'][i])
    record['way'] = list(set(record['way'])) # Make each element unique
    
    with open(record_path, "w+") as record_f:
        json.dump(record, record_f, ensure_ascii=False, indent=4)
                        