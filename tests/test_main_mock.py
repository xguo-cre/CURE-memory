import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import main


class FakeAgent:
    def __init__(self, args):
        self.args = args
        self.calls = []

    def invoke(self, case_id, image, text, info, **kwargs):
        self.calls.append({
            'case_id': case_id,
            'image': image,
            'text': text,
            'info': info,
            'kwargs': kwargs,
        })
        return {
            'output': '<think>mock reasoning</think><answer>A</answer>',
            'trace': {
                'case_id': case_id,
                'image': image,
                'tool_called': True,
                'tool_call_count': 1,
                'rethink_count': 1,
                'steps': [
                    {'node': 'lrm_inference_node', 'assistant_text': '<think>mock reasoning</think><answer>A</answer>'},
                    {'node': 'tool_call_node', 'tool_messages': [{'name': 'mock_tool', 'status': 'success'}]},
                    {'node': 'lrm_rethink_node', 'assistant_text': '<think>refined reasoning</think><answer>A</answer>'},
                ],
            }
        }


class MainWorkflowMockTest(unittest.TestCase):
    def test_parse_args_supports_lrm_only_flag(self):
        with patch('sys.argv', ['main.py', '--lrm-only']):
            args = main.parse_args()

        self.assertTrue(args.lrm_only)
        self.assertFalse(args.memory)
        self.assertEqual(args.log_dir, 'log')

    def test_parse_args_supports_custom_log_dir(self):
        with patch('sys.argv', ['main.py', '--log_dir', 'custom_logs']):
            args = main.parse_args()

        self.assertEqual(args.log_dir, 'custom_logs')

    def test_run_writes_outputs_without_real_agent_or_api(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            metadata_path = root / 'metadata.json'
            prompt_path = root / 'prompts.txt'
            save_json = root / 'output.json'

            metadata = [
                {
                    'qid': 'case-1',
                    'question': 'What is the best answer?',
                    'options': ['alpha', 'beta'],
                    'img_name': 'img_1.png',
                },
                {
                    'qid': 'case-2',
                    'question': 'What is the follow-up answer?',
                    'options': ['gamma', 'delta'],
                    'img_name': 'img_2.png',
                },
            ]
            prompt_text = '[VQA_user]\nQuestion: {question}\nOptions:\n{options}\n'

            metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
            prompt_path.write_text(prompt_text, encoding='utf-8')

            args = SimpleNamespace(
                metadata_path=str(metadata_path),
                prompt_file=str(prompt_path),
                save_json=str(save_json),
                image_root=str(root / 'images'),
                memory=False,
            )

            main.run(args, agent_cls=FakeAgent)

            output_jsonl = save_json.with_suffix(save_json.suffix + 'l')
            self.assertTrue(output_jsonl.exists())
            self.assertTrue(save_json.exists())

            output_items = json.loads(save_json.read_text(encoding='utf-8'))
            self.assertEqual(len(output_items), 2)
            self.assertEqual(output_items[0]['output'], '<think>mock reasoning</think><answer>A</answer>')
            self.assertEqual(output_items[1]['output'], '<think>mock reasoning</think><answer>A</answer>')
            self.assertEqual(output_items[0]['modality_type'], 'chest_xray')
            self.assertIn('xray', output_items[0]['tool_modalities'])


if __name__ == '__main__':
    unittest.main()
