import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import main


class RecordingAgent:
    instances = []

    def __init__(self, args):
        self.args = args
        self.calls = []
        self.__class__.instances.append(self)

    def invoke(self, case_id, image, text, info, **kwargs):
        self.calls.append({
            'case_id': case_id,
            'image': image,
            'text': text,
            'info': info,
            'kwargs': kwargs,
        })
        return {'output': '<answer>A</answer>'}


class DatasetAdapterIntegrationTest(unittest.TestCase):
    def setUp(self):
        RecordingAgent.instances.clear()

    def _run_main(self, metadata: list[dict], image_names: list[str]):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            metadata_path = root / 'metadata.json'
            prompt_path = root / 'prompts.txt'
            save_json = root / 'output.json'
            image_root = root / 'images'
            image_root.mkdir()

            for name in image_names:
                (image_root / name).write_bytes(b'')

            metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
            prompt_path.write_text('[VQA_user]\nQuestion: {question}\nOptions:\n{options}\n', encoding='utf-8')

            args = SimpleNamespace(
                metadata_path=str(metadata_path),
                prompt_file=str(prompt_path),
                save_json=str(save_json),
                image_root=str(image_root),
                memory=False,
            )

            main.run(args, agent_cls=RecordingAgent)
            output_items = json.loads(save_json.read_text(encoding='utf-8'))
            return RecordingAgent.instances[-1].calls, output_items

    def test_medxpert_schema_is_normalized_for_current_pipeline(self):
        calls, output_items = self._run_main(
            metadata=[{
                'id': 'MM-39',
                'question': 'Question stem here\nAnswer Choices: (A) alpha (B) beta',
                'options': {'B': 'beta', 'A': 'alpha'},
                'label': 'B',
                'images': ['medxpert.png'],
                'medical_task': 'Basic Science',
                'body_system': 'Respiratory',
                'question_type': 'Reasoning',
            }],
            image_names=['medxpert.png'],
        )

        self.assertEqual(calls[0]['case_id'], 'MM-39')
        self.assertTrue(calls[0]['image'].endswith('medxpert.png'))
        self.assertIn('xray', calls[0]['kwargs']['tool_modalities'])
        self.assertIn('chest_xray', calls[0]['kwargs']['tool_modalities'])
        self.assertIn('Dataset: MedXpertQA', calls[0]['info'])
        self.assertEqual(output_items[0]['options'], ['alpha', 'beta'])
        self.assertEqual(output_items[0]['answer_index'], 1)
        self.assertIn('xray', output_items[0]['tool_modalities'])

    def test_omni_schema_is_normalized_for_current_pipeline(self):
        calls, output_items = self._run_main(
            metadata=[{
                'dataset': 'COVIDx',
                'question_id': 'omni-1',
                'question_type': 'Diagnosis',
                'question': 'What is the most likely diagnosis?',
                'gt_answer': 'COVID-19',
                'image_path': 'omni.png',
                'option_A': 'Normal',
                'option_B': 'COVID-19',
                'option_C': 'Tuberculosis',
                'modality_type': 'chest_xray',
            }],
            image_names=['omni.png'],
        )

        self.assertEqual(calls[0]['case_id'], 'omni-1')
        self.assertIn('xray', calls[0]['kwargs']['tool_modalities'])
        self.assertIn('Dataset: COVIDx', calls[0]['info'])
        self.assertIn('Modality: chest_xray', calls[0]['info'])
        self.assertEqual(output_items[0]['answer'], 'COVID-19')
        self.assertEqual(output_items[0]['answer_index'], 1)
        self.assertIn('xray', output_items[0]['tool_modalities'])


if __name__ == '__main__':
    unittest.main()
