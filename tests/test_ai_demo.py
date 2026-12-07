import unittest

from ai_demo import (
    analyze_text,
    estimate_sentiment,
    extract_keywords,
    split_sentences,
    summarize,
    tokenize,
)


class TextAnalysisTests(unittest.TestCase):
    def test_tokenize_normalizes_words(self):
        self.assertEqual(tokenize("AI's GREAT; isn't it?"), ["ai's", "great", "isn't", "it"])

    def test_split_sentences(self):
        self.assertEqual(
            split_sentences("First sentence. Second sentence!"),
            ["First sentence.", "Second sentence!"],
        )

    def test_keywords_ignore_stop_words(self):
        self.assertEqual(
            extract_keywords("Python is useful and Python is great."),
            ["python", "useful", "great"],
        )

    def test_sentiment_positive(self):
        self.assertEqual(estimate_sentiment("This is great and useful.")["label"], "Positive")

    def test_sentiment_negative(self):
        self.assertEqual(estimate_sentiment("This is a terrible problem and failure.")["label"], "Negative")

    def test_sentiment_neutral(self):
        self.assertEqual(estimate_sentiment("The notebook is on the table.")["label"], "Neutral")

    def test_summary_respects_sentence_limit(self):
        text = "Python is useful. Java is powerful. Tests improve quality."
        self.assertEqual(len(split_sentences(summarize(text, 2))), 2)

    def test_analyze_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            analyze_text("   ")

    def test_analyze_returns_expected_fields(self):
        result = analyze_text("AI is useful. It can improve work.")
        self.assertEqual(result["word_count"], 7)
        self.assertIn("sentiment", result)
        self.assertIn("keywords", result)
        self.assertIn("summary", result)


if __name__ == "__main__":
    unittest.main()
