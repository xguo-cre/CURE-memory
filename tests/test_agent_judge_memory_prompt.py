import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

PROMPTS = """
[agent_judge_system]
base system

[agent_judge_system_with_memory]
memory system

[agent_judge_user]
VQA instance:
{vqa_info}

Atomic claims:
{unreliable_claims}

[agent_judge_user_with_memory]
VQA instance:
{vqa_info}

Atomic claims:
{unreliable_claims}

Cached tool evidence:
{memory_text}
""".strip()


class AgentJudgePromptTest(unittest.TestCase):
    def test_build_agent_input_uses_memory_prompt_when_memory_exists(self):
        try:
            from nodes.agent_judge import build_agent_input
        except ModuleNotFoundError as exc:
            self.skipTest(f'agent_judge dependencies unavailable: {exc}')

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prompt_path = root / 'prompts.txt'

            prompt_path.write_text(PROMPTS, encoding='utf-8')

            state = {
                'vqa_info': 'Question: demo',
                'unreliable_claims': [{'claim': 'There is `cardiomegaly`.'}],
                'image_path': str(root / 'image.png'),
                'agent_messages': [],
                'memory_list': [{'source': 'web_search', 'text': 'should stay hidden this round', 'raw_ref': 0}],
                'judge_memory_text': '[Tool: chest_xray_classification] strong positive signals.',
            }

            with patch('nodes.agent_judge.encode_base64_image', return_value={'url': 'data:image/png;base64,mock'}):
                messages = build_agent_input(state, str(prompt_path))

            self.assertEqual(messages[0].content, 'memory system')
            self.assertIn('Cached tool evidence:', messages[1].content[0]['text'])
            self.assertIn('strong positive signals.', messages[1].content[0]['text'])
            self.assertNotIn('should stay hidden this round', messages[1].content[0]['text'])

    def test_build_agent_input_keeps_base_prompt_without_memory(self):
        try:
            from nodes.agent_judge import build_agent_input
        except ModuleNotFoundError as exc:
            self.skipTest(f'agent_judge dependencies unavailable: {exc}')

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prompt_path = root / 'prompts.txt'

            prompt_path.write_text(PROMPTS, encoding='utf-8')

            state = {
                'vqa_info': 'Question: demo',
                'unreliable_claims': [{'claim': 'There is `cardiomegaly`.'}],
                'image_path': str(root / 'image.png'),
                'agent_messages': [],
            }

            with patch('nodes.agent_judge.encode_base64_image', return_value={'url': 'data:image/png;base64,mock'}):
                messages = build_agent_input(state, str(prompt_path))

            self.assertEqual(messages[0].content, 'base system')
            self.assertNotIn('Cached tool evidence:', messages[1].content[0]['text'])


if __name__ == '__main__':
    unittest.main()
