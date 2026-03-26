import argparse
import os
from tqdm import tqdm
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
    parser.add_argument('--tool_model_dir', type=str, default='/data/usrs/xguo/.torchxrayvision/models_data')  # noqa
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


def configure_runtime_env():
    """Populate runtime env vars lazily so tests can import this module safely."""
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0,1')
    os.environ.setdefault('BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')

    api_key_path = 'docs/api_key.txt'
    tavily_key_path = 'docs/tavily_api_key.txt'
    if 'API_KEY' not in os.environ and os.path.exists(api_key_path):
        with open(api_key_path, 'r', encoding='utf-8') as f:
            os.environ['API_KEY'] = f.read().strip()
    if 'TAVILY_API_KEY' not in os.environ and os.path.exists(tavily_key_path):
        with open(tavily_key_path, 'r', encoding='utf-8') as f:
            os.environ['TAVILY_API_KEY'] = f.read().strip()


def get_agent_class():
    from agent.frame import Agent
    return Agent


def run(args, agent_cls=None):
    if agent_cls is None:
        agent_cls = get_agent_class()

    # 初始化智能体
    agent = agent_cls(args)

    # 准备数据
    metadata = read_json(args.metadata_path)
    prompt = load_prompts_from_file(args.prompt_file)['VQA_user']
    trace_path = os.path.join(os.path.dirname(args.save_json), 'trace.jsonl') if os.path.dirname(args.save_json) else 'trace.jsonl'
    if os.path.exists(args.save_json + 'l'):
        finished_qid = [item['qid'] for item in read_jsonl(args.save_json + 'l')]
    else:
        finished_qid = []
    for item in tqdm(metadata):
        if item['qid'] in finished_qid:
            continue
        question = item['question']
        options = [f'{chr(65 + i)}) {opt}' for i, opt in enumerate(item['options'])]
        text = prompt.format(question=question, options='\n'.join(options)).strip()
        image = os.path.join(args.image_root, str(item['img_name']))
        info = f'Question: {question} ' + '; '.join(options)

        # 执行智能体并存储最终答案
        result = agent.invoke(item['qid'], image, text, info)
        if isinstance(result, dict) and 'output' in result:
            item['output'] = result['output']
            trace_record = result.get('trace')
        else:
            item['output'] = result
            trace_record = None
        write_jsonl_line(item, args.save_json + 'l')
        if trace_record is not None:
            write_jsonl_line(trace_record, trace_path)

    # 转换为 json
    write_json(read_jsonl(args.save_json + 'l'), args.save_json)


def main():
    configure_runtime_env()
    args = parse_args()
    run(args)


if __name__ == '__main__':
    main()
