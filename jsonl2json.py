import json

input_file = 'batch_runs/outputs/MedVLM-R1/output_MedVLM-R1_MedXpert.jsonl'
output_file = 'batch_runs/outputs/MedVLM-R1/output_MedVLM-R1_MedXpert.json'

data = []

# 读取 JSONL 并解析每行
with open(input_file, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            data.append(json.loads(line))

# 写入标准的 JSON 文件
with open(output_file, 'w', encoding='utf-8') as f:
    # ensure_ascii=False 保证中文正常显示，indent=4 让格式美观
    json.dump(data, f, ensure_ascii=False, indent=4)

print(f"转换完成！已生成 {output_file}")