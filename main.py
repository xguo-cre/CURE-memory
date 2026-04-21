import argparse
import os
from tqdm import tqdm
from utils import load_prompts_from_file, normalize_sample, read_json, read_jsonl, write_json, write_jsonl_line

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--memory', dest='memory', action='store_true')
    parser.add_argument('--no-memory', dest='memory', action='store_false')
    parser.set_defaults(memory=False)
    parser.add_argument('--lrm-only', dest='lrm_only', action='store_true')
    parser.add_argument('--no-lrm-only', dest='lrm_only', action='store_false')
    parser.set_defaults(lrm_only=False)

    # 数据集和文档参数
    parser.add_argument('--image_root', type=str, default='/data/processed/OmniMedVQA-CXR-300/images') #/data/processed/MIMIC-CXR-VQA-eval    /data/processed/OmniMedVQA-CXR-300  /data/processed/MedXpertQA-CXR  /data/processed/MedXpert_radiology  /data/processed/SLAKE-CXR-test
    parser.add_argument('--metadata_path', type=str, default='/data/processed/OmniMedVQA-CXR-300/metadata.json')
    parser.add_argument('--prompt_file', type=str, default='docs/prompts.txt')
    parser.add_argument('--save_json', type=str, default='output.json')
    parser.add_argument('--log_dir', type=str, default='log')

    # 模型名参数
    parser.add_argument('--lrm_model_name', type=str, default='/data/LLM_Weights/JZPeterPan/MedVLM-R1')  # noqa  /data/LLM_Weights/byrLLCC/ChestX-Reasoner /data/LLM_Weights/yuxianglai117/Med-R1  /data/LLM_Weights/JZPeterPan/MedVLM-R1
    parser.add_argument('--agent_model_name', type=str, default='qwen3-vl-plus')
    parser.add_argument('--api_model_name', type=str, default='qwen3-30b-a3b-instruct-2507')
    parser.add_argument('--tool_model_dir', type=str, default='/data/usrs/xguo/.torchxrayvision/models_data')  # noqa
    parser.add_argument('--hf_model_dir', type=str, default='/data/LLM_Weights')

    # RLM 参数
    # parser.add_argument('--lrm_device', type=str, default='cuda:0')  # 在 vllm 中无效，会默认使用显卡 cuda:0
    parser.add_argument('--max_model_len', type=int, default=4096)
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_tokens', type=int, default=2048)
    parser.add_argument('--log_probs_k', type=int, default=5)  # noqa

    # agent 参数
    parser.add_argument('--agent_device', type=str, default='cuda:1')
    parser.add_argument('--nli_device', type=str, default=None)
    parser.add_argument('--context_uq_batch_size', type=int, default=100)
    parser.add_argument('--safe-runtime', dest='safe_runtime', action='store_true')
    parser.add_argument('--no-safe-runtime', dest='safe_runtime', action='store_false')
    parser.set_defaults(safe_runtime=False)
    parser.add_argument('--agent_temp_dir', type=str, default='temp')
    parser.add_argument('--maximum_rethink_times', type=int, default=3)
    return parser.parse_args()


def apply_runtime_profile(args):
    """Apply conservative runtime defaults without skipping any workflow nodes."""
    if args.safe_runtime:
        # Keep enough KV-cache budget for the multimodal vLLM engine while
        # still reducing later-node pressure by moving NLI work off GPU.
        args.gpu_memory_utilization = max(args.gpu_memory_utilization, 0.7)
        args.context_uq_batch_size = min(args.context_uq_batch_size, 16)
        if args.nli_device is None:
            args.nli_device = 'cpu'
    elif args.nli_device is None:
        args.nli_device = args.agent_device
    return args


def configure_runtime_env():
    """Populate runtime env vars lazily so tests can import this module safely."""
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '2,3')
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
    if os.path.exists(args.save_json + 'l'):
        finished_qid = [item['qid'] for item in read_jsonl(args.save_json + 'l')]
    else:
        finished_qid = []
    for item in tqdm(metadata):
        sample = normalize_sample(item, args.image_root)
        if sample['qid'] in finished_qid:
            continue
        question = sample['question']
        options = [f'{chr(65 + i)}) {opt}' for i, opt in enumerate(sample['options'])]
        text = prompt.format(question=question, options='\n'.join(options)).strip()
        image_paths = sample['image_paths']
        image = image_paths[0]
        extra_lines = [sample['extra_info']]
        if 'xray' not in sample['tool_modalities']:
            extra_lines.append('X-ray-specific tools are unavailable for this sample in the current pipeline.')
        if len(image_paths) > 1:
            extra_lines.append(
                f'Image Count: {len(image_paths)}; this pipeline currently uses only the first image: "{image}".'
            )
        info = '\n'.join(line for line in extra_lines if line).strip()
        if info:
            info += '\n'
        info += f'Question: {question}\nOptions: ' + '; '.join(options)

        # 执行智能体并存储最终答案
        result = agent.invoke(sample['qid'], image, text, info, tool_modalities=sample['tool_modalities'])
        output_item = dict(item)
        output_item.update({
            'qid': sample['qid'],
            'question': sample['question'],
            'options': sample['options'],
            'image_paths': sample['image_paths'],
            'modality_type': sample['modality_type'],
            'tool_modalities': sample['tool_modalities'],
        })
        if sample.get('answer') is not None and 'answer' not in output_item:
            output_item['answer'] = sample['answer']
        if sample.get('answer_index') is not None and 'answer_index' not in output_item:
            output_item['answer_index'] = sample['answer_index']
        if isinstance(result, dict) and 'output' in result:
            output_item['output'] = result['output']
        else:
            output_item['output'] = result
        write_jsonl_line(output_item, args.save_json + 'l')

    # 转换为 json
    write_json(read_jsonl(args.save_json + 'l'), args.save_json)


def main():
    configure_runtime_env()
    args = apply_runtime_profile(parse_args())
    run(args)


if __name__ == '__main__':
    main()
