"""Evaluate newsIQ without normalized duplicate articles crossing partitions."""
import argparse
import json
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def normalize(text):
    text = re.sub(r"https?://\S+|www\.\S+|<[^>]*>", " ", str(text).lower())
    return re.sub(r"[^a-z]+", " ", text).strip()


def evaluate(frame, text_col="Full_Text", target_col="Category", group_col=None,
             seed=42, test_size=0.2):
    required = [text_col, target_col] + ([group_col] if group_col else [])
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if text_col == target_col or group_col in (text_col, target_col):
        raise ValueError("Use distinct text, target and optional group columns.")
    data = frame[required].copy().dropna(subset=required)
    data["normalized"] = data[text_col].map(normalize)
    data = data[data["normalized"].astype(bool)].copy()
    if data.empty:
        raise ValueError("No usable articles.")
    if (data.groupby("normalized")[target_col].nunique() > 1).any():
        raise ValueError("Identical normalized articles have conflicting labels.")
    if group_col and (data.groupby("normalized")[group_col].nunique() > 1).any():
        raise ValueError("Identical articles have conflicting group identifiers.")
    before = len(data)
    data = data.drop_duplicates("normalized").reset_index(drop=True)
    group = data[group_col] if group_col else data["normalized"]
    if group.nunique() < 2:
        raise ValueError("At least two groups are required.")
    texts, labels = data["normalized"], data[target_col].astype(str)
    classes = sorted(labels.unique())
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=test_size,
                                         random_state=seed).split(texts, labels, group))
    if set(group.iloc[train]).intersection(group.iloc[test]):
        raise RuntimeError("Group overlap.")
    if len(classes) < 2 or set(labels.iloc[train]) != set(classes):
        raise ValueError("Training groups do not contain all classes.")
    if set(labels.iloc[test]) != set(classes):
        raise ValueError("Test groups do not contain all classes; an all-class holdout is not supported by this split.")

    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LinearSVC(C=0.1))
    model.fit(texts.iloc[train], labels.iloc[train])
    predicted = model.predict(texts.iloc[test])
    return {
        "articles_after_cleaning": before,
        "exact_duplicates_removed": before - len(data),
        "train_articles": len(train),
        "test_articles": len(test),
        "train_groups": int(group.iloc[train].nunique()),
        "test_groups": int(group.iloc[test].nunique()),
        "group_policy": group_col or "exact-normalized-text-only",
        "test_missing_classes": sorted(set(classes) - set(labels.iloc[test])),
        "labels": classes,
        "macro_f1": float(f1_score(labels.iloc[test], predicted, labels=classes,
                                   average="macro", zero_division=0)),
        "classification_report": classification_report(
            labels.iloc[test], predicted, labels=classes, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(labels.iloc[test], predicted, labels=classes).tolist(),
        "limitation": "Near-duplicate templates may still cross the split without reliable template/source groups.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--text", default="Full_Text")
    parser.add_argument("--target", default="Category")
    parser.add_argument("--group", help="Verified source/story/template identifier")
    args = parser.parse_args()
    print(json.dumps(evaluate(pd.read_csv(args.csv), args.text, args.target, args.group), indent=2))


if __name__ == "__main__":
    main()
