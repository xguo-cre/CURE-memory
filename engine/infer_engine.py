import inspect
import torch
from typing import Literal
from collections import UserList
from transformers import GenerationConfig
from vllm import LLM, SamplingParams
from utils import encode_base64_image


class Messages(UserList):
    def __init__(self, init_list=None):
        super().__init__(init_list or [])

    def add(self, role: Literal['system', 'user', 'assistant'], text: str, image: str | None = None):
        """向消息列表中加入结构化的消息"""
        content = [{'type': 'text', 'text': text}]
        if image:
            content.append({'type': 'image_url', 'image_url': encode_base64_image(image)})
        self.append({'role': role, 'content': content})
        return self


class InferenceEngine:
    """基于 vLLM 的大模型前向推理引擎"""
    def __init__(self, args, model: LLM):
        self.args = args
        self.model = model
        self.tokenizer = model.llm_engine.tokenizer

    def load_generation_config(self, model_name):
        """从 HF 模型配置中加载默认生成参数，并加入自定义参数"""
        config = GenerationConfig.from_pretrained(model_name)
        params_dict = {k: v for k, v in config.__dict__.items()
                       if v and k in inspect.signature(SamplingParams).parameters.keys()}
        params_dict['seed'] = self.args.seed
        params_dict['max_tokens'] = self.args.max_tokens
        params_dict['logprobs'] = self.args.log_probs_k  # noqa
        sampling_params = SamplingParams(**params_dict)
        return sampling_params

    def find_think_pos(self, output_ids: list[int]) -> int:
        """找到 <think> 对应的最后一个 token 的下一个 token 序号"""
        think_pos = 0  # 没有 <think> 时默认放在开头
        decoded_text = ''
        for i, token_id in enumerate(output_ids):
            token_text = self.tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False
            )
            decoded_text = decoded_text + token_text
            if '<think>' in decoded_text:
                think_pos = i + 1
                break
        return think_pos

    def find_think_end_pos(self, output_ids: list[int]) -> int:
        """找到 </think> 对应的首个 token 序号"""
        think_end_pos = len(output_ids)  # 没有 </think> 时默认放在末尾
        decoded_text = ''
        for i, token_id in enumerate(output_ids[::-1]):
            token_text = self.tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False
            )
            decoded_text = token_text + decoded_text
            if '</think>' in decoded_text:
                think_end_pos = len(output_ids) - i - 1
                break
        return think_end_pos

    def inference(self, messages):
        """
        模型的前向推理函数
        :param messages: 输入的消息列表
        :return: io_text, io_ids, output, think_pos
        """
        # 前向推理
        sampling_params = self.load_generation_config(self.args.lrm_model_name)
        outputs = self.model.chat(messages, sampling_params=sampling_params, use_tqdm=False)
        output = outputs[0]

        # 解码输入输出
        input_ids: list[int] = output.prompt_token_ids
        output_ids: list[int] = list(output.outputs[0].token_ids)
        io_ids = (input_ids, output_ids)
        input_text = self.tokenizer.decode(  # vLLM 内部会将 messages 转换为 prompt_token_ids: list[int]
            output.prompt_token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        io_text = (input_text.replace('<|image_pad|>', ''), output.outputs[0].text)

        # 额外增加一步确定 <think> 和 </think> 对应 token 序号的步骤
        think_pos = self.find_think_pos(output_ids)
        think_end_pos = self.find_think_end_pos(output_ids)
        return io_text, io_ids, output, think_pos, think_end_pos

    def get_generation_trace(self, output, think_pos, think_end_pos):
        """
        从模型生成中获得结构化、可解释的信息
        :param output: vLLM 的输出对象
        :param think_pos: <think> token 的下一个 token 位置
        :param think_end_pos: </think> token 的位置
        :return: input_ids, output_ids, token_dicts
        """
        # 获取 log_probs 数据（vLLM 已经返回 top-k）
        log_probs_list: list[dict] = output.outputs[0].logprobs

        # 构造 token_dicts
        token_dicts: list[dict] = []
        for i, (token_id, log_probs_dict) in enumerate(zip(output.outputs[0].token_ids, log_probs_list)):
            # 只保留 <think> </think> 之间的内容
            if think_pos <= i < think_end_pos:
                # 解码 token_text 以及 log_probs
                token_text = self.tokenizer.decode(token_id, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                log_probs = torch.tensor([v.logprob for v in list(log_probs_dict.values())[:self.args.log_probs_k]])
                # 保存信息到字典
                token_info = {
                    'pos': i,
                    'text': token_text,
                    'token_id': token_id,
                    'log_probs': log_probs,
                }
                token_dicts.append(token_info)
        return token_dicts

    def run(self, messages) -> tuple[tuple[str, str], tuple[list[int], list[int]], list[dict]]:
        """
        进行单一输入数据的前向推理
        :param messages: 输入的消息列表
        :return: io_text(input_text, output_text), io_ids(input_ids, output_ids), token_dicts
        """
        io_text, io_ids, output, think_pos, think_end_pos = self.inference(messages)
        token_dicts = self.get_generation_trace(output, think_pos, think_end_pos)
        return io_text, io_ids, token_dicts
