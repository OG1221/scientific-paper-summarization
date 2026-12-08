import tempfile
import unittest
from pathlib import Path

from benchmark import read_examples, shorten


class BenchmarkInputTests(unittest.TestCase):
    def test_reads_only_requested_examples_in_source_order(self):
        path = Path(__file__).with_name("examples") / "demo.jsonl"
        examples = read_examples(path, limit=1)

        self.assertEqual(len(examples), 1)
        example_id, article, abstract = examples[0]
        self.assertEqual(example_id, 1)
        self.assertTrue(article)
        self.assertTrue(abstract)

    def test_rejects_an_empty_reference_abstract(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text('{"article": "Test article", "abstract": ""}\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "expected non-empty abstract"):
                read_examples(path, limit=1)

    def test_lead_3_omits_the_fourth_sentence(self):
        article = "First sentence. Second sentence! Third sentence? Fourth sentence."
        self.assertEqual(shorten(article), "First sentence. Second sentence! Third sentence?")


if __name__ == "__main__":
    unittest.main()
