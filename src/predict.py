"""Command-line prediction with the saved model.

    python -m src.predict "These cookies arrived stale and tasted awful."
    python -m src.predict --interactive
"""
from __future__ import annotations

import argparse

import joblib

from src import config
from src.preprocess import clean_text


def load_model(path=None):
    return joblib.load(path or (config.MODELS / "best_model.joblib"))


def predict(text: str, model=None) -> dict:
    model = model or load_model()
    clean = clean_text(text)
    proba = model.predict_proba([clean])[0]
    classes = list(model.classes_)
    best = int(proba.argmax())
    return {
        "text": text,
        "label": classes[best],
        "confidence": float(proba[best]),
        "probabilities": {c: float(p) for c, p in zip(classes, proba)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="*", help="review text")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    if args.interactive:
        model = load_model()
        print("Type a review and press Enter (empty line to quit).")
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                break
            out = predict(text, model)
            print(f"  -> {out['label']}  ({out['confidence']*100:.1f}%)")
        return

    text = " ".join(args.text)
    out = predict(text)
    print(f"{out['label']}  ({out['confidence']*100:.1f}% confidence)")
    for label, p in sorted(out["probabilities"].items(), key=lambda kv: -kv[1]):
        print(f"  {label:<9} {p*100:5.1f}%")


if __name__ == "__main__":
    main()
