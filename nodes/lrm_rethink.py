from langchain_core.prompts import PromptTemplate
from utils import load_prompts_from_file


def build_rethink_input(state, prompt_file):
    """这里的第二轮输入没有再次指定图像，因为经过测试，模型能够正常获取对话历史中的图像"""
    # 获取信息
    lrm_messages = state['lrm_messages']
    advises = state['advises']

    # 如果消息列表中已经包含一轮反思，则去除首次回复和反思提示词
    if len(lrm_messages) > 3:  # system, user, *assistant, *user, assistant
        del lrm_messages.data[-2]
        del lrm_messages.data[-2]

    # 构造提示词输入
    prompt = PromptTemplate(
        template=load_prompts_from_file(prompt_file)['lrm_rethink'],
        input_variables=['mistakes']
    ).format(mistakes=advises)
    lrm_messages.add(role='user', text=prompt)
    return lrm_messages
