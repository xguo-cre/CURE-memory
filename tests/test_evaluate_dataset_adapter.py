import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import evaluate_datasets


class EvaluateDatasetAdapterTest(unittest.TestCase):
    def _run_evaluate(self, metadata: list[dict], outputs: list[dict], use_metadata: bool = True):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            metadata_path = root / 'metadata.json'
            output_path = root / 'output.json'
            save_path = root / 'metric.json'
            image_root = root / 'images'
            image_root.mkdir()

            metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
            output_path.write_text(json.dumps(outputs, ensure_ascii=False), encoding='utf-8')

            args = SimpleNamespace(
                metadata_path=str(metadata_path) if use_metadata else None,
                image_root=str(image_root),
                output_file=str(output_path),
                save_file=str(save_path),
            )
            evaluate_datasets.run(args)
            return json.loads(save_path.read_text(encoding='utf-8'))

    def test_mimic_style_metadata_evaluates(self):
        result = self._run_evaluate(
            metadata=[{
                'qid': 'case-1',
                'question': 'What is the answer?',
                'options': ['alpha', 'beta'],
                'img_name': 'img.png',
                'answer': 'beta',
            }],
            outputs=[{
                'qid': 'case-1',
                'output': '<answer>B</answer>',
            }],
        )

        self.assertEqual(result[0]['Accuracy'], 1.0)
        self.assertEqual(result[1]['evaluate'], 'right')

    def test_medxpert_style_metadata_evaluates(self):
        result = self._run_evaluate(
            metadata=[{
                'id': 'MM-39',
                'question': 'Question stem\nAnswer Choices: (A) alpha (B) beta',
                'options': {'A': 'alpha', 'B': 'beta'},
                'label': 'B',
                'images': ['img.png'],
                'medical_task': 'Basic Science',
                'body_system': 'Respiratory',
                'question_type': 'Reasoning',
            }],
            outputs=[{
                'qid': 'MM-39',
                'options': ['alpha', 'beta'],
                'answer_index': 1,
                'output': '<answer>B</answer>',
            }],
            use_metadata=False,
        )

        self.assertEqual(result[0]['Accuracy'], 1.0)
        self.assertEqual(result[1]['evaluate'], 'right')

    def test_text_answer_can_match_option_text(self):
        result = self._run_evaluate(
            metadata=[{
                'id': 'MM-57',
                'question': 'Question stem\nAnswer Choices: (A) alpha (B) beta',
                'options': {'A': 'alpha', 'B': 'beta'},
                'label': 'B',
                'images': ['img.png'],
                'medical_task': 'Basic Science',
                'body_system': 'Respiratory',
                'question_type': 'Reasoning',
            }],
            outputs=[{
                'qid': 'MM-57',
                'options': ['alpha', 'beta'],
                'answer_index': 1,
                'output': '<answer>beta</answer>',
            }],
            use_metadata=False,
        )

        self.assertEqual(result[0]['Accuracy'], 1.0)
        self.assertEqual(result[1]['evaluate'], 'right')

    def test_slake_style_labeled_option_text_evaluates(self):
        result = self._run_evaluate(
            metadata=[{
                'question_id': '11982',
                'question': 'Are there abnormalities in this image?',
                'option_A': 'yes',
                'option_B': 'no',
                'gt_answer': 'yes',
                'image_path': 'img.png',
                'dataset': 'SLAKE',
                'modality_type': 'chest_xray',
                'question_type': 'closed',
            }],
            outputs=[{
                'qid': '11982',
                'options': ['yes', 'no'],
                'answer_index': 0,
                'output': '<answer>B) no</answer>',
            }],
            use_metadata=False,
        )

        self.assertEqual(result[0]['Accuracy'], 0.0)
        self.assertEqual(result[1]['evaluate'], 'wrong')

    def test_slake_style_natural_language_option_text_evaluates(self):
        result = self._run_evaluate(
            metadata=[{
                'question_id': '11971',
                'question': 'Which organ is abnormal?',
                'option_A': 'heart',
                'option_B': 'lung',
                'gt_answer': 'lung',
                'image_path': 'img.png',
                'dataset': 'SLAKE',
                'modality_type': 'chest_xray',
                'question_type': 'closed',
            }],
            outputs=[{
                'qid': '11971',
                'options': ['heart', 'lung'],
                'answer_index': 1,
                'output': '<answer>The abnormal organ in the X-ray image is the lung.</answer>',
            }],
            use_metadata=False,
        )

        self.assertEqual(result[0]['Accuracy'], 1.0)
        self.assertEqual(result[1]['evaluate'], 'right')


if __name__ == '__main__':
    unittest.main()
