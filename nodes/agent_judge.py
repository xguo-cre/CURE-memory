from langchain_core.prompts import PromptTemplate
from langchain.messages import SystemMessage, HumanMessage
from utils import load_prompts_from_file, encode_base64_image


def build_agent_input(state, prompt_file):
    # 获取信息
    vqa_info = state['vqa_info']
    unreliable_claims = {str(i): item['claim'].replace('`', '') for i, item in enumerate(state['unreliable_claims'])}
    image_url = encode_base64_image(state['image_path'])
    prompts = load_prompts_from_file(prompt_file)
    use_memory = bool(state.get('judge_memory_text', '').strip())
    system_key = 'agent_judge_system_with_memory' if use_memory else 'agent_judge_system'
    user_key = 'agent_judge_user_with_memory' if use_memory else 'agent_judge_user'
    template_kwargs = {
        'vqa_info': vqa_info,
        'unreliable_claims': unreliable_claims,
    }
    if use_memory:
        template_kwargs['memory_text'] = state.get('judge_memory_text', '') or 'No cached tool evidence yet.'
    # 构造提示词输入
    system_prompt = prompts[system_key]
    human_prompt = PromptTemplate(
        template=prompts[user_key],
        input_variables=list(template_kwargs.keys())
    ).format(**template_kwargs)
    human_content = [
        {'type': 'text', 'text': human_prompt},
        {'type': 'image_url', 'image_url': image_url},
    ]
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_content)] + state['agent_messages']
    return messages
