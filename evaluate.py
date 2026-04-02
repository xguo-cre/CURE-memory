from utils import read_json, write_json


def main():
    metadata_file = '/data/processed/MIMIC-CXR-VQA-eval/metadata.json'
    output_file = 'output_memory_MIMIC.json'
    save_file = 'metric_memory_MIMIC.json'

    gt = {}
    for item in read_json(metadata_file):
        gt[item['qid']] = item['options'].index(item['answer'].lower())

    output = read_json(output_file)
    counter = 0
    for item in output:
        # res = item['output'].split('</think>')[-1].strip()
        res = item['output'].split('<answer>')[-1].split('</answer>')[0].strip()
        if len(res) == 1 and 'A' <= res <= 'Z':
            res_id = ord(res) - ord('A')
            if res_id == gt[item['qid']]:
                counter += 1
                item['evaluate'] = 'right'
            else:
                item['evaluate'] = 'wrong'
        else:
            item['evaluate'] = 'failed'
    acc = counter / len(output)
    print(f'Accuracy: {acc}')
    output = [{'Accuracy': acc}] + output
    write_json(output, save_file)


if __name__ == "__main__":
    main()
