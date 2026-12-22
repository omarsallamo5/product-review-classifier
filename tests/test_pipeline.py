"""Unit tests for the parts that are easy to get silently wrong.

Run with:  python -m unittest discover -s tests -v
(also collected by pytest)
"""
import unittest

import numpy as np
import pandas as pd

from src import config, models
from src.features import numeric_frame
from src.preprocess import clean_text, is_probably_english


class TestCleaning(unittest.TestCase):
    def test_strips_html_and_urls(self):
        raw = "Great <br /> product!<br /><br />See http://example.com/x for more &amp; enjoy"
        out = clean_text(raw)
        self.assertNotIn("<", out)
        self.assertNotIn("http", out)
        self.assertNotIn("&amp;", out)
        self.assertIn("Great product", out)

    def test_keeps_negation(self):
        self.assertIn("not", clean_text("This is not good at all").split())

    def test_empty_input(self):
        self.assertEqual(clean_text(""), "")


class TestLanguageFilter(unittest.TestCase):
    def test_english_kept(self):
        self.assertTrue(is_probably_english("I love this product and I would buy it again tomorrow"))

    def test_spanish_dropped(self):
        self.assertFalse(is_probably_english(
            "El producto es muy bueno pero el envio fue muy lento y la caja llego rota"))

    def test_short_review_always_kept(self):
        self.assertTrue(is_probably_english("Bueno"))


class TestFeatures(unittest.TestCase):
    def test_numeric_frame(self):
        frame = numeric_frame(pd.Series(["Wow!!! Great?? 123", ""]))
        self.assertEqual(list(frame.columns), config.NUMERIC_FEATURES)
        self.assertEqual(frame.loc[0, "exclamation_count"], 3)
        self.assertEqual(frame.loc[0, "question_count"], 2)
        self.assertEqual(frame.loc[1, "char_len"], 0)
        self.assertFalse(frame.isna().any().any())

    def test_labels_cover_every_score(self):
        for score in range(1, 6):
            self.assertIn(config.SCORE_TO_LABEL[score], config.LABELS)


class TestPipeline(unittest.TestCase):
    def test_fit_and_predict(self):
        texts = pd.Series([
            "excellent coffee great taste love it",
            "terrible stale awful waste of money",
            "it was ok nothing special average",
        ] * 40)
        labels = pd.Series(["Positive", "Negative", "Neutral"] * 40)
        pipe = models.build_pipeline("Logistic Regression")
        pipe.fit(texts, labels)
        preds = pipe.predict(["this coffee is wonderful and fresh"])
        self.assertIn(preds[0], config.LABELS)
        proba = pipe.predict_proba(["this coffee is wonderful and fresh"])
        self.assertAlmostEqual(float(proba.sum(axis=1)[0]), 1.0, places=6)

    def test_accepts_list_and_series(self):
        texts = pd.Series(["great product love it", "awful waste of money"] * 60)
        labels = pd.Series(["Positive", "Negative"] * 60)
        pipe = models.build_pipeline("Naive Bayes")
        pipe.fit(texts, labels)
        self.assertEqual(len(pipe.predict(["good stuff"])), 1)


if __name__ == "__main__":
    unittest.main()
