import unittest

import pandas as pd
from evaluate_grouped import evaluate, normalize


class NewsEvaluationTests(unittest.TestCase):
    def sample(self):
        words = ["apple", "banana", "cherry", "date", "elderberry", "fig",
                 "grape", "honeydew", "kiwi", "lemon"]
        return pd.DataFrame([
            {"Full_Text": f"{kind} report about {word}", "Category": kind, "source": word}
            for word in words for kind in ("Sports", "Science")
        ])

    def test_normalization(self):
        self.assertEqual(normalize("NEWS! 123 <a>"), "news")

    def test_duplicate_rows_are_removed(self):
        data = self.sample()
        data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
        result = evaluate(data, group_col="source")
        self.assertEqual(result["exact_duplicates_removed"], 1)
        self.assertEqual(result["train_groups"] + result["test_groups"], 10)
        self.assertEqual(result["train_articles"] + result["test_articles"], 20)

    def test_single_class_per_group_cannot_report_all_class_holdout(self):
        data = pd.DataFrame([
            {"Full_Text": "football match recap", "Category": "Sports", "template": "s"},
            {"Full_Text": "team tournament result", "Category": "Sports", "template": "s"},
            {"Full_Text": "planet telescope observation", "Category": "Science", "template": "c"},
            {"Full_Text": "orbit space experiment", "Category": "Science", "template": "c"},
        ])
        with self.assertRaisesRegex(ValueError, "groups do not contain all classes"):
            evaluate(data, group_col="template", test_size=0.5)

    def test_conflicting_labels_rejected(self):
        data = self.sample()
        data.loc[1, "Full_Text"] = data.loc[0, "Full_Text"]
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            evaluate(data)

    def test_conflicting_groups_rejected(self):
        data = self.sample()
        row = data.iloc[[0]].copy()
        row["source"] = "other"
        data = pd.concat([data, row], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "conflicting group"):
            evaluate(data, group_col="source")


if __name__ == "__main__":
    unittest.main()
