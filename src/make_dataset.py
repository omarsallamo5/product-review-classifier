"""Parse the raw Amazon Fine Food Reviews file, clean it, and write the splits.

The file holds 568,454 reviews and does not fit comfortably in memory on a
small machine, so parsing, cleaning and writing are done as one streaming
pass.  Every filter counts what it removes and the counts end up in
``reports/cleaning_report.json``.

Usage
-----
    python -m src.make_dataset
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import re
from array import array
from collections import Counter

from src import config
from src.preprocess import clean_text, is_probably_english
from src.utils import dump_json, get_logger, set_seed

log = get_logger("make_dataset")

FIELD_MAP = {
    "product/productId": "product_id",
    "review/userId": "user_id",
    "review/profileName": "profile_name",
    "review/helpfulness": "helpfulness",
    "review/score": "score",
    "review/time": "time_epoch",
    "review/summary": "summary",
    "review/text": "text",
}
LINE_RE = re.compile(r"^([\w/]+):\s?(.*)$")
OUT_COLS = ["product_id", "user_id", "profile_name", "score", "time_epoch", "summary",
            "text", "text_clean", "word_count", "label", "split"]

MIN_WORDS = 3
MAX_CHARS = 6_000


def iter_blocks(path):
    """Yield one dict per review block from the raw 'key: value' file."""
    current = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                if current:
                    yield current
                    current = {}
                continue
            match = LINE_RE.match(line)
            if not match:
                continue
            key = FIELD_MAP.get(match.group(1))
            if key:
                current[key] = match.group(2)
    if current:
        yield current


def split_for(row_id: int) -> str:
    """Deterministic, class-independent split assignment (stratified by hash)."""
    u = int(hashlib.md5(f"split-{row_id}-{config.SEED}".encode()).hexdigest()[:8], 16) / 2**32
    if u < config.SPLIT_FRACTIONS["train"]:
        return "train"
    if u < config.SPLIT_FRACTIONS["train"] + config.SPLIT_FRACTIONS["val"]:
        return "val"
    return "test"


def main() -> None:
    set_seed(config.SEED)
    stats = {
        "parsing": {"raw_records": 0, "malformed_blocks": 0},
        "missing_values": {"empty_text": 0, "empty_summary": 0, "missing_score": 0,
                           "missing_user_id": 0, "missing_time": 0,
                           "helpfulness_num_gt_den": 0},
        "dropped_invalid_score_or_time": 0,
        "dropped_exact_duplicates": 0,
        "dropped_too_short": 0,
        "dropped_duplicate_text_across_products": 0,
        "dropped_non_english": 0,
        "rows_over_char_cap": 0,
        "raw_html_markup": 0,
        "raw_html_entities": 0,
    }
    seen_exact: set[int] = set()
    seen_text: set[int] = set()
    lengths = array("i")
    word_lengths = array("i")
    class_counts = Counter()
    score_hist = Counter()
    n_written = 0
    min_ts, max_ts = None, None

    with gzip.open(config.CLEAN_FILE, "wt", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=OUT_COLS)
        writer.writeheader()

        for rec in iter_blocks(config.RAW_FILE):
            stats["parsing"]["raw_records"] += 1
            text = (rec.get("text") or "").strip()
            summary = (rec.get("summary") or "").strip()
            score_raw = rec.get("score")
            ts_raw = rec.get("time_epoch")

            if not text:
                stats["missing_values"]["empty_text"] += 1
            if not summary:
                stats["missing_values"]["empty_summary"] += 1
            if not rec.get("user_id"):
                stats["missing_values"]["missing_user_id"] += 1
            if not score_raw:
                stats["missing_values"]["missing_score"] += 1
            if not ts_raw:
                stats["missing_values"]["missing_time"] += 1
            helpful = rec.get("helpfulness", "") or ""
            if "/" in helpful:
                num, den = helpful.split("/", 1)
                try:
                    if int(num) > int(den):
                        stats["missing_values"]["helpfulness_num_gt_den"] += 1
                except ValueError:
                    pass

            try:
                score = int(float(score_raw))
                ts = int(float(ts_raw))
            except (TypeError, ValueError):
                stats["dropped_invalid_score_or_time"] += 1
                continue
            if not 1 <= score <= 5:
                stats["dropped_invalid_score_or_time"] += 1
                continue

            exact_key = hash((rec.get("product_id"), rec.get("user_id"), text))
            if exact_key in seen_exact:
                stats["dropped_exact_duplicates"] += 1
                continue
            seen_exact.add(exact_key)

            if "<br" in text.lower() or "<p>" in text.lower():
                stats["raw_html_markup"] += 1
            if "&amp;" in text or "&quot;" in text or "&#" in text:
                stats["raw_html_entities"] += 1

            clean = clean_text(text)
            words = clean.split()
            if len(words) < MIN_WORDS:
                stats["dropped_too_short"] += 1
                continue

            text_key = hash(clean.lower())
            if text_key in seen_text:
                stats["dropped_duplicate_text_across_products"] += 1
                continue
            seen_text.add(text_key)

            if not is_probably_english(clean):
                stats["dropped_non_english"] += 1
                continue

            lengths.append(len(clean))
            word_lengths.append(len(words))
            if len(clean) > MAX_CHARS:
                stats["rows_over_char_cap"] += 1
                continue

            label = config.SCORE_TO_LABEL[score]
            class_counts[label] += 1
            score_hist[score] += 1
            min_ts = ts if min_ts is None else min(min_ts, ts)
            max_ts = ts if max_ts is None else max(max_ts, ts)

            writer.writerow({
                "product_id": rec.get("product_id", ""),
                "user_id": rec.get("user_id", ""),
                "profile_name": rec.get("profile_name", ""),
                "score": score,
                "time_epoch": ts,
                "summary": summary,
                "text": text,
                "text_clean": clean,
                "word_count": len(words),
                "label": label,
                "split": split_for(n_written),
            })
            n_written += 1
            if n_written % 100_000 == 0:
                log.info("written %s rows", n_written)

    import numpy as np
    from datetime import datetime, timezone

    q = np.percentile(np.frombuffer(lengths, dtype=np.int32), [25, 50, 75, 99.9])
    q1, med, q3, p999 = (float(x) for x in q)
    iqr = q3 - q1
    total = sum(class_counts.values())
    stats["outliers"] = {
        "char_length_q1": round(q1, 1), "median": round(med, 1), "char_length_q3": round(q3, 1),
        "iqr": round(iqr, 1), "iqr_upper_fence": round(q3 + 1.5 * iqr, 1),
        "p999_chars": round(p999, 1), "cap_applied_chars": MAX_CHARS,
        "rows_over_cap_dropped": stats["rows_over_char_cap"],
    }
    stats["target"] = {
        "rows_after_cleaning": total,
        "class_counts": {k: class_counts[k] for k in config.LABELS},
        "class_share_pct": {k: round(class_counts[k] / total * 100, 2) for k in config.LABELS},
        "imbalance_ratio_majority_to_minority": round(
            max(class_counts.values()) / min(class_counts.values()), 2),
        "score_histogram": dict(sorted(score_hist.items())),
        "date_range": [datetime.fromtimestamp(min_ts, timezone.utc).date().isoformat(),
                       datetime.fromtimestamp(max_ts, timezone.utc).date().isoformat()],
        "mean_words": round(sum(word_lengths) / max(len(word_lengths), 1), 1),
        "median_words": float(np.median(np.frombuffer(word_lengths, dtype=np.int32))),
    }
    dump_json(stats, config.CLEANING_REPORT)
    log.info("cleaning finished: %s rows kept", total)


if __name__ == "__main__":
    main()
