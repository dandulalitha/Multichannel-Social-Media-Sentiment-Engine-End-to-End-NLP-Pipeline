import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import analysis


class FakeAnalyzer:
    def polarity_scores(self, text):
        if "great" in text.lower():
            return {"compound": 0.8}
        if "bad" in text.lower():
            return {"compound": -0.8}
        return {"compound": 0.0}


class AnalysisTest(unittest.TestCase):
    def test_finds_xquik_text_column(self):
        df = pd.DataFrame({"Tweet Text": ["great service"], "Tweet Created At": ["2026-07-05"]})

        self.assertEqual(analysis.find_text_column(df), "Tweet Text")

    def test_loads_legacy_no_header_training_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "training.csv"
            input_path.write_bytes(b"1,brand,Positive,great caf\xe9 launch\n")

            df, text_column = analysis.load_sentiment_source(input_path)

        self.assertEqual(text_column, "Tweet_Content")
        self.assertEqual(df.loc[0, "Tweet_Content"], "great café launch")

    def test_analyze_file_preserves_blank_rows_as_neutral(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "xquik.csv"
            output_path = Path(tmpdir) / "processed.csv"
            input_path.write_text(
                "Tweet Text\nbad delay\n\nokay day\n",
                encoding="utf-8",
            )

            with patch("analysis.build_analyzer", return_value=FakeAnalyzer()):
                df = analysis.analyze_file(input_path, output_path)

            written = pd.read_csv(output_path)

        self.assertEqual(df.loc[0, "AI_Sentiment"], "Negative")
        self.assertEqual(df.loc[1, "AI_Sentiment"], "Neutral")
        self.assertEqual(len(written), 3)
        self.assertEqual(written.loc[0, "AI_Sentiment"], "Negative")


if __name__ == "__main__":
    unittest.main()
