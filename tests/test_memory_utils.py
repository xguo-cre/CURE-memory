import unittest

from agent.memory_utils import (
    append_memory_text,
    build_tool_cache_key,
    summarize_classification_output,
    summarize_report_generation_output,
    summarize_segmentation_output,
    summarize_tool_record,
)


class MemoryUtilsTest(unittest.TestCase):
    def test_classification_summary_ignores_metadata_and_keeps_extremes(self):
        summary = summarize_classification_output({
            'Pleural Effusion': 0.82,
            'Cardiomegaly': 0.74,
            'Pneumothorax': 0.04,
            'metadata': {'note': 'ignore me'},
        })

        self.assertIn('Pleural Effusion (0.82)', summary)
        self.assertIn('Cardiomegaly (0.74)', summary)
        self.assertIn('Pneumothorax (0.04)', summary)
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

    def test_segmentation_summary_is_compact(self):
        summary = summarize_segmentation_output(
            {'image_path': 'temp/image.png', 'organs': ['Heart']},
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

        self.assertIn('Impression says No acute cardiopulmonary abnormality.', summary)
        self.assertIn('Findings mention Mild bibasal atelectatic change.', summary)

    def test_append_memory_text_deduplicates_lines(self):
        memory = append_memory_text('', ['Classification: cached summary.'])
        memory = append_memory_text(memory, ['Classification: cached summary.'])

        self.assertEqual(memory.count('Classification: cached summary.'), 1)

    def test_classification_summary_accepts_string_scores(self):
        summary = summarize_classification_output({
            'Pleural Effusion': '0.82',
            'Pneumothorax': '0.04',
            'metadata': {'note': 'ignore me'},
        })

        self.assertIn('Pleural Effusion (0.82)', summary)
        self.assertIn('Pneumothorax (0.04)', summary)

    def test_segmentation_summary_has_fallback_when_only_metadata_is_returned(self):
        summary = summarize_segmentation_output(
            {'image_path': 'temp/image.png', 'organs': ['Heart']},
            {'metadata': {'img_size': [512, 512]}},
        )

        self.assertEqual(summary, 'Segmentation: no structured organ measurements were returned for Heart.')

    def test_tool_record_supports_web_search_and_llava_med(self):
        web_summary = summarize_tool_record({
            'tool_name': 'web_search',
            'args': {'query': 'example'},
            'raw_output': {'answer': 'PEEP can reduce venous return.'},
        })
        llava_summary = summarize_tool_record({
            'tool_name': 'llava_med_vqa',
            'args': {'question': 'What is shown?'},
            'raw_output': {'answer': 'There is a left pleural effusion.'},
        })

        self.assertEqual(web_summary, 'Web search: PEEP can reduce venous return.')
        self.assertEqual(llava_summary, 'Llava-Med: There is a left pleural effusion.')


if __name__ == '__main__':
    unittest.main()
