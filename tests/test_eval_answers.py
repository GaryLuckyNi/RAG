import tempfile
import unittest
from pathlib import Path

from eval_answers import append_verified_sources, load_answer_eval_cases


class EvalAnswersTest(unittest.TestCase):
    def test_load_answer_eval_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answers.jsonl"
            path.write_text(
                '{"question":"Q","expected_sources":["S"],"must_contain":["A","B"]}\n',
                encoding="utf-8",
            )

            cases = load_answer_eval_cases(path)

        self.assertEqual(
            cases,
            [{"question": "Q", "expected_sources": ["S"], "must_contain": ["A", "B"]}],
        )

    def test_append_verified_sources(self):
        answer = append_verified_sources("answer", ["source one"])

        self.assertIn("Verified retrieved sources:", answer)
        self.assertIn("- source one", answer)


if __name__ == "__main__":
    unittest.main()
