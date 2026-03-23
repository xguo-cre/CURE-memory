from langchain_core.prompts import PromptTemplate
from langchain.messages import SystemMessage, HumanMessage
from utils import load_prompts_from_file, encode_base64_image


def build_agent_input(state, prompt_file):
    # 获取信息
    vqa_info = state['vqa_info']
    unreliable_claims = {str(i): item['claim'].replace('`', '') for i, item in enumerate(state['unreliable_claims'])}
    image_url = encode_base64_image(state['image_path'])
    # 构造提示词输入
    system_prompt = load_prompts_from_file(prompt_file)['agent_judge_system']
    human_prompt = PromptTemplate(
        template=load_prompts_from_file(prompt_file)['agent_judge_user'],
        input_variables=['vqa_info', 'unreliable_claims']
    ).format(vqa_info=vqa_info, unreliable_claims=unreliable_claims)
    human_content = [
        {'type': 'text', 'text': human_prompt},
        {'type': 'image_url', 'image_url': image_url},
    ]
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_content)] + state['agent_messages']
    return messages
