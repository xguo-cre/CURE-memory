import json


CACHEABLE_TOOLS = {
    # 确定性输出的工具
    'chest_xray_classification',
    'chest_xray_segmentation',
    'chest_xray_report_generation',
}

SEGMENTATION_PRIORITY_ORGANS = [
    # 分割工具中优先划分的器官：心脏, 左肺, 右肺, 纵隔, 主动脉, 膈面
    'Heart',
    'Left Lung',
    'Right Lung',
    'Mediastinum',
    'Aorta',
    'Facies Diaphragmatica',
]

MEMORY_HEADER = 'Cached tool evidence for this case:'


def is_cacheable_tool(tool_name: str) -> bool:
    return tool_name in CACHEABLE_TOOLS


def normalize_segmentation_organs(organs) -> list[str] | str:
    # 分割工具输出内容：器官
    if organs is None:
        return '__all__'
    if isinstance(organs, str):
        organs = json.loads(organs)
    return sorted(str(organ).strip() for organ in organs)


def build_tool_cache_key(tool_name: str, args: dict) -> str:
    # cache_key: dict, 根据tool_name去查询对应参数
    if tool_name == 'chest_xray_segmentation':
        normalized_args = {
            'image_path': args['image_path'],
            'organs': normalize_segmentation_organs(args.get('organs')),
        }
    else:
        normalized_args = {
            'image_path': args['image_path'],
        }
    return f'{tool_name}:{json.dumps(normalized_args, sort_keys=True, ensure_ascii=False)}'
    # ensure_ascii=false 允许非 ascii字符原样输出 ,不会转义为 \uxxxx 格式

def format_tool_output_content(output) -> str:
    # 对输出形式进行定义，不转义
    if isinstance(output, (dict, list)):
        return json.dumps(output, ensure_ascii=False, default=str)
    return str(output)


def _format_probability_items(items: list[tuple[str, float]]) -> str:
    # segmentation 对 器官的 confidence_score
    # classfication 对 字符串的概率进行解析
    return ', '.join(f'{name} ({score:.2f})' for name, score in items)


def _coerce_float(value) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def summarize_classification_output(raw_output: dict) -> str:
    # classification 规则：去掉 metadata，保留高置信阳性和少量强阴性，输出 1 句
    scores = []
    for pathology, value in raw_output.items():
        if pathology == 'metadata':
            continue
        score = _coerce_float(value)
        if score is not None:
            scores.append((pathology, score))
    positives = sorted((item for item in scores if item[1] >= 0.7), key=lambda item: item[1], reverse=True)[:3]
    negatives = sorted((item for item in scores if item[1] <= 0.1), key=lambda item: item[1])[:2]

    segments = []
    if positives:
        segments.append(f'high-confidence positive signals for {_format_probability_items(positives)}')
    if negatives:
        segments.append(f'strong negative signals for {_format_probability_items(negatives)}')
    if not segments:
        return 'Classification: no high-confidence positive pathology signals were identified.'
    return 'Classification: ' + '; '.join(segments) + '.'


def summarize_segmentation_output(args: dict, raw_output: dict) -> str | None:
    # segmentation 规则：去掉 metadata，只总结请求器官；若 organs=None，只保留 SEGMENTATION_PRIORITY_ORGANS；
    # 每个器官仅使用 confidence_score、width、height、relative_position
    requested_organs = args.get('organs')
    if isinstance(requested_organs, str):
        requested_organs = json.loads(requested_organs)
    if requested_organs is None:
        requested_organs = SEGMENTATION_PRIORITY_ORGANS

    organ_summaries = []
    for organ in requested_organs:
        metrics = raw_output.get(organ)
        if not isinstance(metrics, dict):
            continue
        parts = [organ]
        confidence = metrics.get('confidence_score')
        if isinstance(confidence, (int, float)):
            parts.append(f'confidence {float(confidence):.2f}')
        width = metrics.get('width')
        height = metrics.get('height')
        if isinstance(width, int) and isinstance(height, int):
            parts.append(f'size {width}x{height} px')
        relative_position = metrics.get('relative_position')
        if isinstance(relative_position, dict):
            top = relative_position.get('top')
            left = relative_position.get('left')
            if isinstance(top, (int, float)) and isinstance(left, (int, float)):
                parts.append(f'position top {float(top):.2f}, left {float(left):.2f}')
        organ_summaries.append(', '.join(parts))

    if not organ_summaries:
        if not requested_organs:
            return 'Segmentation: no structured organ measurements were returned.'
        organs_text = ', '.join(str(organ) for organ in requested_organs)
        return f'Segmentation: no structured organ measurements were returned for {organs_text}.'
    return 'Segmentation: ' + '; '.join(organ_summaries) + '.'


def summarize_report_generation_output(raw_output: dict) -> str | None:
    # report generation 规则：优先 impression，必要时补充不重复的 findings
    impression = str(raw_output.get('impression', '')).strip()
    findings = str(raw_output.get('findings', '')).strip()
    if not impression and not findings:
        return None

    parts = []
    if impression:
        parts.append(f'Impression says {impression.rstrip(".")}.')
    if findings and findings.lower() not in impression.lower():
        parts.append(f'Findings mention {findings.rstrip(".")}.')
    return 'Report generation: ' + ' '.join(parts)


def summarize_web_search_output(raw_output: dict) -> str | None:
    # web_search 的摘要 for memory_text
    answer = str(raw_output.get('answer', '')).strip()
    if not answer:
        return None
    return f'Web search: {answer}'


def summarize_llava_med_output(raw_output: dict) -> str | None:
    # llava_med_vqa 的摘要 for memory_text
    answer = str(raw_output.get('answer', '')).strip()
    if not answer:
        return None
    return f'Llava-Med: {answer}'


def summarize_tool_record(record: dict) -> str | None:
    tool_name = record['tool_name']
    raw_output = record['raw_output']
    if tool_name == 'chest_xray_classification' and isinstance(raw_output, dict):
        return summarize_classification_output(raw_output)
    if tool_name == 'chest_xray_segmentation' and isinstance(raw_output, dict):
        return summarize_segmentation_output(record['args'], raw_output)
    if tool_name == 'chest_xray_report_generation' and isinstance(raw_output, dict):
        return summarize_report_generation_output(raw_output)
    if tool_name == 'web_search' and isinstance(raw_output, dict):
        return summarize_web_search_output(raw_output)
    if tool_name == 'llava_med_vqa' and isinstance(raw_output, dict):
        return summarize_llava_med_output(raw_output)
    return None


def append_memory_text(memory_text: str, new_summaries: list[str]) -> str:
    # memory_text 为简短自然语言列表
    unique_summaries = []
    existing_lines = set(memory_text.splitlines())
    for summary in new_summaries:
        line = f'- {summary}'
        if line not in existing_lines:
            unique_summaries.append(line)
            existing_lines.add(line)

    if not memory_text:
        if not unique_summaries:
            return ''
        return '\n'.join([MEMORY_HEADER, *unique_summaries])
    if not unique_summaries:
        return memory_text
    return memory_text + '\n' + '\n'.join(unique_summaries)
