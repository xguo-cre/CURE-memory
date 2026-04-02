import tempfile
import unittest
from pathlib import Path

from scripts.count_tool_calls import (
    count_tool_calls_by_case,
    count_tool_calls_in_log,
)


SAMPLE_LOG = """2026-03-31 14:57:16,531 | INFO | Node: tool_call_node
2026-03-31 14:57:16,531 | INFO | chest_xray_classification: {
  "args": {
    "image_path": "temp/image.png"
  }
}
2026-03-31 14:57:16,531 | INFO | chest_xray_segmentation: {
  "args": {
    "image_path": "temp/image.png"
  }
}
2026-03-31 14:57:16,532 | INFO | chest_xray_report_generation: {
  "args": {
    "image_path": "temp/image.png"
  }
}
2026-03-31 14:57:17,100 | INFO | chest_xray_classification: {
  "args": {
    "image_path": "temp/image.png"
  }
}
"""


class CountToolCallsTest(unittest.TestCase):
    def test_count_tool_calls_in_log(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / 'sample_tool_call_node.log'
            log_path.write_text(SAMPLE_LOG, encoding='utf-8')

            counts = count_tool_calls_in_log(log_path)

            self.assertEqual(counts['chest_xray_classification'], 2)
            self.assertEqual(counts['chest_xray_segmentation'], 1)
            self.assertEqual(counts['chest_xray_report_generation'], 1)

    def test_count_tool_calls_by_case(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            case_a = root / 'case_a'
            case_b = root / 'case_b'
            case_a.mkdir()
            case_b.mkdir()
            (case_a / 'one_tool_call_node.log').write_text(SAMPLE_LOG, encoding='utf-8')
            (case_b / 'two_tool_call_node.log').write_text(
                SAMPLE_LOG.replace('chest_xray_report_generation', 'web_search'),
                encoding='utf-8',
            )

            results = count_tool_calls_by_case(root)

            self.assertEqual(results['case_a']['chest_xray_classification'], 2)
            self.assertEqual(results['case_a']['chest_xray_report_generation'], 1)
            self.assertEqual(results['case_b']['web_search'], 1)


if __name__ == '__main__':
    unittest.main()
