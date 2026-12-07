"""A small, dependency-free text analysis demo.

This is a transparent, rule-based NLP exercise — not a trained AI model.
All processing happens locally.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from typing import Any


STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "me", "more", "most", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other",
    "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "you", "your", "yours", "yourself", "yourselves",
}

POSITIVE_WORDS = {
    "amazing", "best", "bright", "excellent", "fantastic", "good", "great",
    "happy", "helpful", "improve", "improved", "love", "positive", "success",
    "successful", "useful", "wonderful", "win",
}
NEGATIVE_WORDS = {
    "angry", "awful", "bad", "broken", "fail", "failed", "failure", "hate",
    "poor", "problem", "sad", "terrible", "unhappy", "useless", "worse", "worst",
}

WORD_PATTERN = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str) -> list[str]:
    """Return lowercase word tokens from text."""
    return [word.lower() for word in WORD_PATTERN.findall(text)]


def split_sentences(text: str) -> list[str]:
    """Split text into non-empty sentences."""
    return [part.strip() for part in SENTENCE_PATTERN.split(text.strip()) if part.strip()]


def extract_keywords(text: str, limit: int = 5) -> list[str]:
    """Return the most frequent non-stop words."""
    if limit < 0:
        raise ValueError("limit must be zero or greater")
    words = [word for word in tokenize(text) if word not in STOP_WORDS]
    return [word for word, _ in Counter(words).most_common(limit)]


def summarize(text: str, sentence_count: int = 2) -> str:
    """Create an extractive summary using word-frequency sentence scores."""
    if sentence_count < 0:
        raise ValueError("sentence_count must be zero or greater")
    sentences = split_sentences(text)
    if not sentences or sentence_count == 0:
        return ""

    frequencies = Counter(word for word in tokenize(text) if word not in STOP_WORDS)
    if not frequencies:
        return " ".join(sentences[:sentence_count])

    max_frequency = max(frequencies.values())
    scores: list[tuple[float, int, str]] = []
    for index, sentence in enumerate(sentences):
        words = [word for word in tokenize(sentence) if word not in STOP_WORDS]
        score = sum(frequencies[word] / max_frequency for word in words)
        if words:
            score /= len(words)
        scores.append((score, index, sentence))

    selected = sorted(scores, key=lambda item: (-item[0], item[1]))[:sentence_count]
    selected.sort(key=lambda item: item[1])
    return " ".join(sentence for _, _, sentence in selected)


def estimate_sentiment(text: str) -> dict[str, Any]:
    """Estimate sentiment with a small positive/negative word list."""
    words = tokenize(text)
    positive = sum(word in POSITIVE_WORDS for word in words)
    negative = sum(word in NEGATIVE_WORDS for word in words)
    label = "Positive" if positive > negative else "Negative" if negative > positive else "Neutral"
    return {"label": label, "positive": positive, "negative": negative}


def analyze_text(text: str, summary_sentences: int = 2) -> dict[str, Any]:
    """Run all analysis steps and return their results."""
    if not text or not text.strip():
        raise ValueError("Please provide non-empty text.")
    words = tokenize(text)
    sentences = split_sentences(text)
    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "sentiment": estimate_sentiment(text),
        "keywords": extract_keywords(text),
        "summary": summarize(text, summary_sentences),
    }


def print_report(result: dict[str, Any]) -> None:
    """Print analysis results in a readable terminal format."""
    sentiment = result["sentiment"]
    print("\nAI TEXT ANALYSIS")
    print("----------------")
    print(f"Words:       {result['word_count']}")
    print(f"Sentences:   {result['sentence_count']}")
    print(
        f"Sentiment:   {sentiment['label']} "
        f"({sentiment['positive']} positive, {sentiment['negative']} negative signals)"
    )
    print(f"Keywords:    {', '.join(result['keywords']) or 'None'}")
    print("\nSUMMARY")
    print("-------")
    print(result["summary"] or "No summary available.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze text locally with a simple, rule-based NLP demo."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Text to analyze.")
    source.add_argument("--file", type=Path, help="UTF-8 text file to analyze.")
    parser.add_argument(
        "--summary-sentences",
        type=int,
        default=2,
        help="Number of sentences in the extractive summary (default: 2).",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.summary_sentences < 0:
        parser.error("--summary-sentences must be zero or greater")
    try:
        text = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
        result = analyze_text(text, args.summary_sentences)
    except OSError as error:
        parser.error(f"could not read input file: {error}")
    except ValueError as error:
        parser.error(str(error))
    print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
