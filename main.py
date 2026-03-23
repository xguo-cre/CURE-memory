import os
os.environ['CUDA_VISIBLE_DEVICES'] = '2,3'
os.environ['API_KEY'] = open('docs/api_key.txt', 'r').read().strip()
os.environ['BASE_URL'] = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
os.environ['TAVILY_API_KEY'] = open('docs/tavily_api_key.txt', 'r').read().strip()  # noqa
os.environ['HF_HUB_OFFLINE'] = '1'
import argparse
from tqdm import tqdm
from agent.frame import Agent
from utils import load_prompts_from_file, read_json, read_jsonl, write_json, write_jsonl_line


def parse_args():
    parser = argparse.ArgumentParser()

    # 数据集和文档参数
    parser.add_argument('--image_root', type=str, default='/data/processed/MIMIC-CXR-VQA-eval/images')
    parser.add_argument('--metadata_path', type=str, default='/data/processed/MIMIC-CXR-VQA-eval/metadata.json')
    parser.add_argument('--prompt_file', type=str, default='docs/prompts.txt')
    parser.add_argument('--save_json', type=str, default='output.json')

    # 模型名参数
    parser.add_argument('--lrm_model_name', type=str, default='/data/LLM_Weights/byrLLCC/ChestX-Reasoner')  # noqa
    parser.add_argument('--agent_model_name', type=str, default='qwen3-vl-plus')
    parser.add_argument('--api_model_name', type=str, default='qwen3-30b-a3b-instruct-2507')
    parser.add_argument('--tool_model_dir', type=str, default='/data/usrs/xza/tool_model')  # noqa
    parser.add_argument('--hf_model_dir', type=str, default='/data/LLM_Weights')

    # RLM 参数
    # parser.add_argument('--lrm_device', type=str, default='cuda:0')  # 在 vllm 中无效，会默认使用显卡 cuda:0
    parser.add_argument('--max_model_len', type=int, default=8192)
    parser.add_argument('--gpu_memory_utilization', type=int, default=0.9)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_tokens', type=int, default=2048)
    parser.add_argument('--log_probs_k', type=int, default=5)  # noqa

    # agent 参数
    parser.add_argument('--agent_device', type=str, default='cuda:1')
    parser.add_argument('--agent_temp_dir', type=str, default='temp')
    parser.add_argument('--maximum_rethink_times', type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()

    # 初始化智能体
    agent = Agent(args)

    # 准备数据
    metadata = read_json(args.metadata_path)
    if os.path.exists(args.save_json + 'l'):
        finished_qid = [item['qid'] for item in read_jsonl(args.save_json + 'l')]
    else:
        finished_qid = []
    data = []
    for item in tqdm(metadata):
        if item['qid'] in finished_qid:
            continue
        question = item['question']
        options = [f'{chr(65 + i)}) {opt}' for i, opt in enumerate(item['options'])]
        prompt = load_prompts_from_file(args.prompt_file)['VQA_user']
        text = prompt.format(question=question, options='\n'.join(options)).strip()
        image = os.path.join(args.image_root, str(item['img_name']))
        info = f'Question: {question} ' + '; '.join(options)
        data.append({'id': item['qid'], 'image': image, 'text': text, 'info': info})

        # 执行智能体并存储最终答案
        item['output'] = agent.invoke(item['qid'], image, text, info)
        write_jsonl_line(item, args.save_json + 'l')

    # 转换为 json
    write_json(read_jsonl(args.save_json + 'l'), args.save_json)


if __name__ == '__main__':
    main()
