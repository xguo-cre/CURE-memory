import os
import io
import re
import json
import base64

try:
    from PIL import Image
    _PIL_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - exercised by import-time availability checks
    Image = None  # type: ignore[assignment]
    _PIL_IMPORT_ERROR = exc


def load_prompts_from_file(file_path: str) -> dict[str, str]:
    """
    从文件中读取多个 prompt，每个 prompt 要以 [<prompt_name>] 标出
    :param file_path: 包含 prompts 的文件路径
    :return: A dictionary of prompt names and their content.
    """
    prompts = {}
    current_prompt = None
    current_content = []
    with open(file_path, 'r') as file:
        for line in file:
            line = line.rstrip('\n')
            if line.startswith('[') and line.endswith(']'):
                if current_prompt:
                    prompts[current_prompt] = '\n'.join(current_content).strip()
                current_prompt = line[1:-1]
                current_content = []
            else:
                current_content.append(line)
    if current_prompt:
        prompts[current_prompt] = '\n'.join(current_content).strip()
    return prompts


def encode_base64_image(image_path: str) -> dict:
    if Image is None:
        raise RuntimeError(f'Pillow is required to encode images: {_PIL_IMPORT_ERROR}')
    with Image.open(image_path) as img:
        img = img.convert('L')
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        base64_image = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return {'url': f'data:image/png;base64,{base64_image}'}


def parse_llm_json_output(text: str) -> dict | list | None:
    """解析 LLM 输出的 JSON 内容"""
    try:
        # 去掉可能存在的 ```json ```（有则去除，没有也不影响）
        text = text.strip()
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)

        # 根据括号定位 JSON 内容块
        start = min(i for i in (text.find('['), text.find('{')) if i != -1)
        end = max(i for i in (text.rfind(']'), text.rfind('}')) if i > start)

        # 解析 JSON，这里 dict 键的顺序改变是显示问题，json.dumps(data) 还是会维持原序
        data = json.loads(text[start:end + 1])
        return data

    except Exception:  # noqa
        return None


def read_json(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def write_json(info: list, path: str):
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=4)


def read_jsonl(path: str) -> list:
    """
    此函数用于读取 jsonl，使用缓冲区的方式读取以防止字符串中出现换行导致读取失败
    :param path: jsonl 文件路径
    :return: 读取到的数据列表
    """
    infos = []
    buffer = ''
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            buffer += line
            try:  # 尝试解析当前缓冲区
                data = json.loads(buffer, strict=False)
                infos.append(data)
                buffer = ''
            except json.JSONDecodeError:  # 如果解析失败，继续读取下一行
                continue
    return infos


def write_jsonl_line(info: dict, path: str):
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(info, ensure_ascii=False) + '\n')
