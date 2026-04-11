import unittest

from agent.memory_utils import (
    build_tool_cache_key,
    judge_record_to_memory_items,
    render_judge_memory_text,
    summarize_classification_output,
    summarize_report_generation_output,
    summarize_segmentation_output,
    tool_record_to_memory_items,
    advise_record_to_memory_items,
)


class MemoryUtilsTest(unittest.TestCase):
    def test_classification_summary_ignores_metadata_and_keeps_extremes(self):
        summary = summarize_classification_output({
            'Pleural Effusion': 0.82,
            'Cardiomegaly': 0.74,
            'Pneumothorax': 0.04,
            'metadata': {'note': 'ignore me'},
        })

        self.assertIn('Pleural Effusion=0.82', summary)
        self.assertIn('Cardiomegaly=0.74', summary)
        self.assertIn('Pneumothorax=0.04', summary)
        self.assertNotIn('metadata', summary)

    def test_segmentation_cache_key_normalizes_organs_order(self):
        key_a = build_tool_cache_key('chest_xray_segmentation', {
            'image_path': 'temp/image.png',
            'organs': ['Heart', 'Left Lung'],
        })
        key_b = build_tool_cache_key('chest_xray_segmentation', {
            'image_path': 'temp/image.png',
            'organs': ['Left Lung', 'Heart'],
        })
        self.assertEqual(key_a, key_b)

    def test_segmentation_summary_is_compact_without_args(self):
        summary = summarize_segmentation_output(
            {
                'Heart': {
                    'confidence_score': 0.91,
                    'width': 210,
                    'height': 178,
                    'relative_position': {'top': 0.56, 'left': 0.49},
                },
                'metadata': {'img_size': [512, 512]},
            }
        )

        self.assertIn('Heart, confidence 0.91', summary)
        self.assertIn('size 210x178 px', summary)
        self.assertIn('position top 0.56, left 0.49', summary)
        self.assertNotIn('metadata', summary)

    def test_report_summary_prefers_impression(self):
        summary = summarize_report_generation_output({
            'impression': 'No acute cardiopulmonary abnormality.',
            'findings': 'Mild bibasal atelectatic change.',
        })

        self.assertIn('Impression: No acute cardiopulmonary abnormality.', summary)
        self.assertIn('Findings: Mild bibasal atelectatic change.', summary)

    def test_tool_record_supports_web_search(self):
        items = tool_record_to_memory_items({
            'source': 'web_search',
            'raw': {'answer': 'PEEP can reduce venous return.'},
        }, raw_ref=0)

        self.assertEqual(items, [{
            'source': 'web_search',
            'text': 'PEEP can reduce venous return.',
            'raw_ref': 0,
        }])

    def test_advise_record_expands_into_memory_items(self):
        items = advise_record_to_memory_items({
            'source': 'advise_organize',
            'raw': [{'sentence': 'No pleural effusion is seen.', 'mistake': 'Conflicts with evidence.'}],
        }, raw_ref=1)

        self.assertEqual(items, [{
            'source': 'advise_organize',
            'sentence': 'No pleural effusion is seen.',
            'mistake': 'Conflicts with evidence.',
            'raw_ref': 1,
        }])

    def test_judge_record_expands_into_fallback_memory_items(self):
        items = judge_record_to_memory_items({
            'source': 'agent_judge',
            'raw': {'0': 'Conflicts with available evidence.'},
        }, raw_ref=2)

        self.assertEqual(items, [{
            'source': 'agent_judge',
            'claim_id': '0',
            'reason': 'Conflicts with available evidence.',
            'raw_ref': 2,
        }])

    def test_render_judge_memory_text_deduplicates_lines(self):
        text = render_judge_memory_text([
            {'source': 'web_search', 'text': 'PEEP can reduce preload.', 'raw_ref': 0},
            {'source': 'web_search', 'text': 'PEEP can reduce preload.', 'raw_ref': 1},
            {'source': 'advise_organize', 'sentence': 'Sentence', 'mistake': 'Reason', 'raw_ref': 2},
        ])

        self.assertEqual(text.count('[Tool: web_search] PEEP can reduce preload.'), 1)
        self.assertIn('[Advice] Sentence: "Sentence" Mistake: Reason', text)


if __name__ == '__main__':
    unittest.main()
