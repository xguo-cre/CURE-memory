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


def _coerce_float(value) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _format_probability_items(items: list[tuple[str, float]]) -> str:
    return '; '.join(f'{name}={score:.2f}' for name, score in items)


def summarize_classification_output(raw_output: dict) -> str:
    # classification 规则：去掉 metadata，succes，cache，保留raw_output
    scores = []
    for pathology, value in raw_output.items():
        if pathology == 'metadata':
            continue
        score = _coerce_float(value)
        if score is not None:
            scores.append((pathology, score))
    positives = sorted((item for item in scores if item[1] >= 0.7), key=lambda item: item[1], reverse=True)[:3]
    negatives = sorted((item for item in scores if item[1] <= 0.1), key=lambda item: item[1])[:2]

    parts = []
    if positives:
        parts.append(_format_probability_items(positives))
    if negatives:
        parts.append(_format_probability_items(negatives))
    if not parts:
        return 'No high-confidence positive pathology signals were identified.'
    return '; '.join(parts)


def summarize_segmentation_output(raw_output: dict) -> str:
    # 直接从 raw 里枚举所有非 metadata 的器官 key
    organ_names = [
        organ for organ in SEGMENTATION_PRIORITY_ORGANS if isinstance(raw_output.get(organ), dict)
    ]
    organ_names.extend(
        organ for organ, metrics in raw_output.items()
        if organ != 'metadata' and organ not in organ_names and isinstance(metrics, dict)
    )

    organ_summaries = []
    for organ in organ_names:
        metrics = raw_output.get(organ)
        if not isinstance(metrics, dict):
            continue
        parts = [organ]
        confidence = _coerce_float(metrics.get('confidence_score'))
        if confidence is not None:
            parts.append(f'confidence {confidence:.2f}')
        width = metrics.get('width')
        height = metrics.get('height')
        if isinstance(width, int) and isinstance(height, int):
            parts.append(f'size {width}x{height} px')
        relative_position = metrics.get('relative_position')
        if isinstance(relative_position, dict):
            top = _coerce_float(relative_position.get('top'))
            left = _coerce_float(relative_position.get('left'))
            if top is not None and left is not None:
                parts.append(f'position top {top:.2f}, left {left:.2f}')
        organ_summaries.append(', '.join(parts))

    if not organ_summaries:
        return 'No structured organ measurements were returned.'
    return '; '.join(organ_summaries)


def summarize_report_generation_output(raw_output: dict) -> str | None:
    # report_generation 规则：去掉 metadata，succes，cache，保留raw_output
    impression = str(raw_output.get('impression', '')).strip()
    findings = str(raw_output.get('findings', '')).strip()
    if not impression and not findings:
        return None

    parts = []
    if impression:
        parts.append(f'Impression: {impression.rstrip(".")}.')
    if findings and findings.lower() not in impression.lower():
        parts.append(f'Findings: {findings.rstrip(".")}.')
    return ' '.join(parts)


def summarize_web_search_output(raw_output: dict) -> str | None:
    # web_search 规则：去掉 metadata，succes，cache，保留answer
    answer = str(raw_output.get('answer', '')).strip()
    if not answer:
        return None
    return answer


def summarize_llava_med_output(raw_output: dict) -> str | None:
    # llava_med_output 规则：去掉 metadata，succes，cache，保留answer
    answer = str(raw_output.get('answer', '')).strip()
    if not answer:
        return None
    return answer


def tool_record_to_memory_items(record: dict, raw_ref: int) -> list[dict]:
    source = record['source']
    raw_output = record['raw']
    text = None
    if source == 'chest_xray_classification' and isinstance(raw_output, dict):
        text = summarize_classification_output(raw_output)
    elif source == 'chest_xray_segmentation' and isinstance(raw_output, dict):
        text = summarize_segmentation_output(raw_output)
    elif source == 'chest_xray_report_generation' and isinstance(raw_output, dict):
        text = summarize_report_generation_output(raw_output)
    elif source == 'web_search' and isinstance(raw_output, dict):
        text = summarize_web_search_output(raw_output)
    elif source == 'llava_med_vqa' and isinstance(raw_output, dict):
        text = summarize_llava_med_output(raw_output)

    if not text:
        return []
    return [{'source': source, 'text': text, 'raw_ref': raw_ref}]


def advise_record_to_memory_items(record: dict, raw_ref: int) -> list[dict]:
    items = []
    for advise in record.get('raw', []):
        sentence = str(advise.get('sentence', '')).strip()
        mistake = str(advise.get('mistake', '')).strip()
        if not sentence or not mistake:
            continue
        items.append({
            'source': 'advise_organize',
            'sentence': sentence,
            'mistake': mistake,
            'raw_ref': raw_ref,
        })
    return items


def judge_record_to_memory_items(record: dict, raw_ref: int) -> list[dict]:
    items = []
    raw = record.get('raw', {})
    if not isinstance(raw, dict):
        return items
    for claim_id, reason in raw.items():
        reason_text = str(reason).strip()
        if not reason_text:
            continue
        items.append({
            'source': 'agent_judge',
            'claim_id': str(claim_id),
            'reason': reason_text,
            'raw_ref': raw_ref,
        })
    return items


def record_to_memory_items(record: dict, raw_ref: int) -> list[dict]:
    source = record.get('source')
    if source == 'advise_organize':
        return advise_record_to_memory_items(record, raw_ref)
    if source == 'agent_judge':
        return judge_record_to_memory_items(record, raw_ref)
    return tool_record_to_memory_items(record, raw_ref)


def render_judge_memory_text(memory_list: list[dict]) -> str:
    rendered_lines = []
    seen = set()
    for item in memory_list:
        source = item.get('source')
        if source == 'advise_organize':
            line = f'[Advice] Sentence: "{item["sentence"]}" Mistake: {item["mistake"]}'
        elif source == 'agent_judge':
            line = f'[Judge] Claim {item["claim_id"]}: {item["reason"]}'
        else:
            line = f'[Tool: {source}] {item["text"]}'
        if line in seen:
            continue
        seen.add(line)
        rendered_lines.append(line)
    return '\n'.join(rendered_lines)
