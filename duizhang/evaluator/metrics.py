"""Rule-based metrics for couplet evaluation."""

import re
from typing import Dict, Tuple

import jieba
import jieba.posseg as pseg
from pypinyin import Style, pinyin
from sklearn.feature_extraction.text import TfidfVectorizer

from ..core.constants import ALL_PUNCTUATION


class RuleBasedMetrics:
    """Rule-based metrics for couplet evaluation."""

    @staticmethod
    def check_length_match(input_line: str, expected: str, generated: str) -> float:
        if not generated or not expected:
            return 0.0
        n, m = len(expected), len(generated)
        return max(0.0, 1.0 - abs(m - n) / n)

    @staticmethod
    def check_duplicate_match(input_line: str, expected: str, generated: str) -> Tuple[float, int, str]:
        input_clean = re.sub(f"[{re.escape(ALL_PUNCTUATION)}]", "", input_line)
        generated_clean = re.sub(f"[{re.escape(ALL_PUNCTUATION)}]", "", generated)

        if not input_clean or not generated_clean:
            return 0.0, 0, "none"

        duplicates = {}
        for char in generated_clean:
            if char in input_clean:
                duplicates[char] = duplicates.get(char, 0) + 1

        duplicate_count = sum(duplicates.values())
        non_duplicate_ratio = 1.0 - duplicate_count / len(generated_clean)
        dup_str = "".join(f"{c}({n})" for c, n in duplicates.items()) if duplicates else "none"
        return non_duplicate_ratio, duplicate_count, dup_str

    @staticmethod
    def check_pos_match(input_line: str, expected: str, generated: str) -> float:
        if not generated:
            return 0.0
        input_pos = [tag for _, tag in pseg.cut(input_line)]
        generated_pos = [tag for _, tag in pseg.cut(generated)]
        min_len = min(len(input_pos), len(generated_pos))
        if min_len == 0:
            return 0.0
        matches = sum(1 for i, g in zip(input_pos[:min_len], generated_pos[:min_len]) if i == g)
        return matches / min_len

    @staticmethod
    def check_structure_match(input_line: str, expected: str, generated: str) -> float:
        expected_punct = [i for i, c in enumerate(expected) if re.match(r"[，。？！、；：]", c)]
        generated_punct = [i for i, c in enumerate(generated) if re.match(r"[，。？！、；：]", c)]
        if not expected_punct and not generated_punct:
            return 1.0
        if not expected_punct or not generated_punct:
            return 0.0
        matches = sum(1 for p in generated_punct if p in expected_punct)
        return matches / max(len(expected_punct), len(generated_punct))

    @staticmethod
    def check_rhythm_match(input_line: str, expected: str, generated: str) -> float:
        if len(generated) != len(expected):
            return 0.0
        expected_words = list(jieba.cut(expected))
        generated_words = list(jieba.cut(generated))
        expected_lengths = [len(w) for w in expected_words]
        generated_lengths = [len(w) for w in generated_words]
        min_len = min(len(expected_lengths), len(generated_lengths))
        if min_len == 0:
            return 0.0
        matches = sum(1 for e, g in zip(expected_lengths[:min_len], generated_lengths[:min_len]) if e == g)
        return matches / min_len

    @staticmethod
    def check_tone_match(input_line: str, expected: str, generated: str) -> float:
        if not generated:
            return 0.0
        min_length = min(len(input_line), len(generated))
        if min_length == 0:
            return 0.0

        def get_tones(text: str):
            tones = pinyin(text, style=Style.TONE3)
            pattern = []
            for syllable in tones:
                tone_num = re.search(r"\d", syllable[0])
                tone = int(tone_num.group()) if tone_num else 1
                pattern.append("ping" if tone in [1, 2] else "ze")
            return pattern

        input_tones = get_tones(input_line)[:min_length]
        generated_tones = get_tones(generated)[:min_length]
        opposites = sum(
            1 for i, g in zip(input_tones, generated_tones)
            if (i == "ping" and g == "ze") or (i == "ze" and g == "ping")
        )
        return opposites / min_length

    @staticmethod
    def check_content_relevance(input_line: str, expected: str, generated: str) -> float:
        if not generated:
            return 0.0
        input_clean = re.sub(f"[{re.escape(ALL_PUNCTUATION)}]", "", input_line)
        generated_clean = re.sub(f"[{re.escape(ALL_PUNCTUATION)}]", "", generated)
        if not input_clean or not generated_clean:
            return 0.0

        corpus = [input_clean, generated_clean]
        char_vectorizer = TfidfVectorizer(analyzer="char")
        try:
            char_tfidf = char_vectorizer.fit_transform(corpus)
            char_sim = (char_tfidf[0] * char_tfidf[1].T).toarray()[0][0]
        except Exception:
            char_sim = 0.0

        input_words = " ".join(jieba.cut(input_clean))
        generated_words = " ".join(jieba.cut(generated_clean))
        word_corpus = [input_words, generated_words]
        word_vectorizer = TfidfVectorizer()
        try:
            word_tfidf = word_vectorizer.fit_transform(word_corpus)
            word_sim = (word_tfidf[0] * word_tfidf[1].T).toarray()[0][0]
        except Exception:
            word_sim = 0.0

        def get_key_words(text: str):
            return [w for w, flag in pseg.cut(text) if any(flag.startswith(p) for p in ["n", "v", "a"])]

        input_keywords = get_key_words(input_clean)
        generated_keywords = get_key_words(generated_clean)
        topic_sim = 0.0
        if input_keywords and generated_keywords:
            topic_sim = min(len(input_keywords), len(generated_keywords)) / max(len(input_keywords), len(generated_keywords))

        return max(0.0, min(1.0, 0.2 * char_sim + 0.5 * word_sim + 0.3 * topic_sim))

    @staticmethod
    def check_imagery_correspondence(input_line: str, expected: str, generated: str) -> float:
        def get_nouns(text: str):
            return [w for w, flag in pseg.cut(text) if flag.startswith("n")]

        input_nouns = get_nouns(input_line)
        expected_nouns = get_nouns(expected)
        generated_nouns = get_nouns(generated)

        if not expected_nouns:
            return 0.5

        noun_count_match = (
            min(len(generated_nouns), len(expected_nouns)) / max(len(generated_nouns), len(expected_nouns))
            if expected_nouns and generated_nouns else 0
        )
        input_noun_reflection = (
            min(len(input_nouns), len(generated_nouns)) / max(len(input_nouns), len(generated_nouns))
            if input_nouns and generated_nouns else 0
        )
        return (noun_count_match + input_noun_reflection) / 2

    @classmethod
    def compute_all(cls, input_line: str, expected: str, generated: str) -> Dict[str, float]:
        return {
            "pos_match": cls.check_pos_match(input_line, expected, generated),
            "structure_match": cls.check_structure_match(input_line, expected, generated),
            "rhythm_match": cls.check_rhythm_match(input_line, expected, generated),
            "tone_match": cls.check_tone_match(input_line, expected, generated),
            "content_relevance": cls.check_content_relevance(input_line, expected, generated),
            "imagery_correspondence": cls.check_imagery_correspondence(input_line, expected, generated),
        }

    @classmethod
    def compute_base(cls, input_line: str, expected: str, generated: str) -> Dict[str, float]:
        length = cls.check_length_match(input_line, expected, generated)
        non_dup, _, _ = cls.check_duplicate_match(input_line, expected, generated)
        return {"length_match": length, "no_duplicate": non_dup}
