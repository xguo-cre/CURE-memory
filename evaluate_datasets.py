import argparse
import os

from utils import normalize_sample, read_json, write_json


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata_path', type=str, default=None)
    parser.add_argument('--image_root', type=str, default=None)
    parser.add_argument('--output_file', type=str, default='output.json')
    parser.add_argument('--save_file', type=str, default='metric.json')
    return parser.parse_args()


def resolve_image_root(metadata_path: str, image_root: str | None) -> str:
    if image_root:
        return image_root
    return os.path.join(os.path.dirname(metadata_path), 'images')


def normalize_text(text) -> str:
    return str(text).strip().lower()


def extract_choice_index(output_text: str, options: list[str] | None = None) -> int | None:
    if not isinstance(output_text, str):
        return None
    res = output_text.split('<answer>')[-1].split('</answer>')[0].strip().upper()
    if len(res) == 1 and 'A' <= res <= 'Z':
        return ord(res) - ord('A')
    if options:
        normalized_res = normalize_text(output_text.split('<answer>')[-1].split('</answer>')[0].strip())
        for idx, option in enumerate(options):
            if normalize_text(option) == normalized_res:
                return idx
    return None


def build_ground_truth_from_metadata(metadata_path: str, image_root: str) -> dict[str, int]:
    gt = {}
    for item in read_json(metadata_path):
        sample = normalize_sample(item, image_root)
        if sample['answer_index'] is not None:
            gt[sample['qid']] = sample['answer_index']
    return gt


def build_ground_truth_from_outputs(output: list[dict]) -> dict[str, int]:
    gt = {}
    for item in output:
        if 'Accuracy' in item:
            continue
        qid = str(item.get('qid', ''))
        if not qid:
            continue
        answer_index = item.get('answer_index')
        if isinstance(answer_index, int):
            gt[qid] = answer_index
    return gt


def run(args):
    output = read_json(args.output_file)
    gt = build_ground_truth_from_outputs(output)

    if args.metadata_path:
        image_root = resolve_image_root(args.metadata_path, args.image_root)
        gt_from_metadata = build_ground_truth_from_metadata(args.metadata_path, image_root)
        for qid, answer_index in gt_from_metadata.items():
            gt.setdefault(qid, answer_index)

    counter = 0
    evaluated_count = 0
    for item in output:
        if 'Accuracy' in item:
            continue
        qid = str(item['qid'])
        if qid not in gt:
            item['evaluate'] = 'skipped'
            continue

        evaluated_count += 1
        pred_index = extract_choice_index(item.get('output', ''), item.get('options'))
        if pred_index is None:
            item['evaluate'] = 'failed'
            continue
        if pred_index == gt[qid]:
            counter += 1
            item['evaluate'] = 'right'
        else:
            item['evaluate'] = 'wrong'

    acc = counter / evaluated_count if evaluated_count else 0.0
    print(f'Accuracy: {acc}')
    output = [{'Accuracy': acc, 'Evaluated': evaluated_count}] + output
    write_json(output, args.save_file)


def main():
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
