import os
import re
import json
from openai import OpenAI
from utils import load_prompts_from_file, parse_llm_json_output


class ClaimExtractor:
    """Decompose sentence into atomic claims with support spans."""
    def __init__(self, args, batch_size: int = 20, temperature: int = 0):
        self.args = args
        self.llm_model = args.api_model_name
        self.batch_size = batch_size
        self.temperature = temperature
        self.client = OpenAI(base_url=os.environ['BASE_URL'], api_key=os.environ['API_KEY'])

    def get_json_response(self, system_prompt: str, user_prompt: str) -> dict | list | None:
        messages = [{'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt}]
        completion = self.client.chat.completions.create(
            model=self.llm_model, temperature=self.temperature,
            messages=messages, response_format={'type': 'json_object'})  # type: ignore
        json_output = parse_llm_json_output(completion.choices[0].message.content)
        return json_output

    def claim_extract(self, sentences_dict: dict[str, str]) -> list[dict[str, str]]:
        """
        Run the atomic claim extraction process.
        :param sentences_dict: 划分的句子字典
        :return: 结果字典列表
        """
        # 输入 LLM 得到结果
        system_prompt = load_prompts_from_file(self.args.prompt_file)['claim_extract_system']
        user_prompt = json.dumps(sentences_dict, ensure_ascii=False)
        json_output: list[dict] = self.get_json_response(system_prompt, user_prompt)

        # 限制输出为 list[dict]，否则返回空列表表示没有成功提取到 claims
        if not isinstance(json_output, list) or not all(isinstance(item, dict) for item in json_output):
            return []

        # 后处理
        final_output: list[dict[str, str]] = []
        for obj in json_output:
            if set(obj) != {'sentence', 'claim'}:
                continue  # 确保字典中有且只有这两个键
            idx, claim = obj['sentence'], obj['claim']
            if not isinstance(idx, str):
                idx = str(idx)  # 确保 idx 是字符类型
            if idx not in sentences_dict:
                continue  # 确保 idx 在 sentences_dict 中出现
            matches = re.findall(r'`([^`]+)`', claim)
            if len(matches) != 1:
                continue  # 确保 result['claim'] 只含一个用 `` 标记的 span
            span = matches[0].lower()
            if span not in sentences_dict[idx].lower():
                continue  # 确保 span 在相应句子文本中
            final_output.append({'sentence': idx, 'claim': claim, 'span': span})
        return final_output

    def run(self, sentences_dict: dict[str, str]) -> list[dict]:
        """Run the atomic claim extraction process in batch."""
        claims: list[dict[str, str]] = self.claim_extract(sentences_dict)
        return claims
