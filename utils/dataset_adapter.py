import os
import re


def _strip_medxpert_answer_choices(question: str) -> str:
    return re.split(r'\s*Answer Choices:\s*', question, maxsplit=1)[0].strip()


def _normalize_text(text) -> str:
    return str(text).strip().lower()


def _sorted_option_values(options: dict) -> list[str]:
    return [str(value) for key, value in sorted(options.items(), key=lambda item: str(item[0]))]


def _omni_options(item: dict) -> list[str]:
    pairs = sorted(
        ((key, value) for key, value in item.items() if key.startswith('option_') and value),
        key=lambda pair: pair[0],
    )
    return [str(value) for _, value in pairs]


def _resolve_image_paths(image_root: str, image_names: list[str]) -> list[str]:
    paths = []
    for name in image_names:
        raw_path = str(name)
        paths.append(raw_path if os.path.isabs(raw_path) else os.path.join(image_root, raw_path))
    return paths


def _require_non_empty(value: list[str], field_name: str, sample_id: str) -> list[str]:
    if not value:
        raise ValueError(f'Sample {sample_id} has empty {field_name}.')
    return value


def _canonicalize_modality_type(modality_type) -> str:
    text = str(modality_type or 'medical_image').strip().lower()
    text = text.replace(' ', '_').replace('-', '_')
    if text in {'cxr', 'chest_xray'}:
        return 'chest_xray'
    if text in {'xray', 'x_ray'}:
        return 'xray'
    if text in {'medical_multimodal', 'multimodal'}:
        return 'medical_multimodal'
    return text


CHEST_XRAY_POSITIVE_PATTERNS = [
    r'\bchest radiograph(?:y|ic)?\b',
    r'\bchest x[- ]?ray\b',
    r'\bportable chest\b',
    r'\bcxr\b',
    r'\bchest film\b',
    r'\bpa and lateral chest\b',
]

NON_XRAY_NEGATIVE_PATTERNS = [
    r'\btelemetry rhythm strip\b',
    r'\brhythm strip\b',
    r'\belectrocardiogram\b',
    r'\becg\b',
    r'\bekg\b',
]


def _pattern_score(text: str, patterns: list[str]) -> int:
    return sum(1 for pattern in patterns if re.search(pattern, text))


def _infer_medxpert_modality(item: dict, image_paths: list[str]) -> str:
    question_text = str(item.get('question', '')).lower()
    body_system = _normalize_text(item.get('body_system', ''))
    medical_task = _normalize_text(item.get('medical_task', ''))

    positive_score = _pattern_score(question_text, CHEST_XRAY_POSITIVE_PATTERNS)
    negative_score = _pattern_score(question_text, NON_XRAY_NEGATIVE_PATTERNS)

    if positive_score > 0:
        return 'chest_xray'
    if negative_score > 0:
        return 'medical_multimodal'
    if body_system == 'respiratory':
        return 'chest_xray'
    if medical_task in {'diagnosis', 'treatment'} and len(image_paths) == 1:
        return 'chest_xray'
    return 'medical_multimodal'


def _tool_modalities_for_sample(modality_type: str, image_paths: list[str]) -> list[str]:
    tool_modalities = ['general']
    if len(image_paths) != 1:
        return tool_modalities
    if modality_type == 'chest_xray':
        tool_modalities.extend(['xray', 'chest_xray'])
    elif modality_type == 'xray':
        tool_modalities.append('xray')
    return tool_modalities


def _answer_index_from_value(options: list[str], answer) -> int | None:
    if answer is None:
        return None
    normalized_answer = _normalize_text(answer)
    for idx, option in enumerate(options):
        if _normalize_text(option) == normalized_answer:
            return idx
    return None


def _answer_index_from_label(label, option_count: int) -> int | None:
    if label is None:
        return None
    label_text = str(label).strip().upper()
    if len(label_text) != 1 or not ('A' <= label_text <= 'Z'):
        return None
    index = ord(label_text) - ord('A')
    if 0 <= index < option_count:
        return index
    return None


def normalize_sample(item: dict, image_root: str) -> dict:
    if 'qid' in item and 'img_name' in item:
        question = str(item['question']).strip()
        qid = str(item['qid'])
        options = _require_non_empty([str(option) for option in item['options']], 'options', qid)
        image_paths = _require_non_empty(_resolve_image_paths(image_root, [str(item['img_name'])]), 'image_paths', qid)
        answer = item.get('answer') or item.get('expected_answer')
        return {
            'qid': qid,
            'question': question,
            'options': options,
            'answer': answer,
            'answer_index': _answer_index_from_value(options, answer),
            'image_paths': image_paths,
            'extra_info': 'Dataset: MIMIC-CXR-VQA-eval\nModality: chest_xray',
            'modality_type': 'chest_xray',
            'tool_modalities': ['general', 'xray', 'chest_xray'],
        }

    if 'id' in item and 'images' in item:
        qid = str(item['id'])
        question = _strip_medxpert_answer_choices(str(item['question']))
        options = _require_non_empty(_sorted_option_values(item['options']), 'options', qid)
        image_paths = _require_non_empty(
            _resolve_image_paths(image_root, [str(name) for name in item['images']]),
            'image_paths',
            qid,
        )
        modality_type = _infer_medxpert_modality(item, image_paths)
        extra_parts = [
            'Dataset: MedXpertQA',
            f"Question Type: {item['question_type']}" if item.get('question_type') else '',
            f"Medical Task: {item['medical_task']}" if item.get('medical_task') else '',
            f"Body System: {item['body_system']}" if item.get('body_system') else '',
            f'Modality: {modality_type}',
        ]
        answer = item.get('label')
        return {
            'qid': qid,
            'question': question,
            'options': options,
            'answer': answer,
            'answer_index': _answer_index_from_label(answer, len(options)),
            'image_paths': image_paths,
            'extra_info': '\n'.join(part for part in extra_parts if part),
            'modality_type': modality_type,
            'tool_modalities': _tool_modalities_for_sample(modality_type, image_paths),
        }

    if 'question_id' in item and 'image_path' in item:
        qid = str(item['question_id'])
        options = _require_non_empty(_omni_options(item), 'options', qid)
        modality_type = _canonicalize_modality_type(item.get('modality_type'))
        image_paths = _require_non_empty(_resolve_image_paths(image_root, [str(item['image_path'])]), 'image_paths', qid)
        extra_parts = [
            f"Dataset: {item['dataset']}" if item.get('dataset') else 'Dataset: Omni',
            f"Question Type: {item['question_type']}" if item.get('question_type') else '',
            f"Modality: {modality_type}",
        ]
        answer = item.get('gt_answer')
        return {
            'qid': qid,
            'question': str(item['question']).strip(),
            'options': options,
            'answer': answer,
            'answer_index': _answer_index_from_value(options, answer),
            'image_paths': image_paths,
            'extra_info': '\n'.join(part for part in extra_parts if part),
            'modality_type': modality_type,
            'tool_modalities': _tool_modalities_for_sample(modality_type, image_paths),
        }

    raise ValueError(f'Unsupported metadata format for sample keys: {sorted(item.keys())}')
