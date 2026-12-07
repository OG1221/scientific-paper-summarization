"""Export an ordered PubMed test sample for benchmark.py."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


ROWS_API = "https://datasets-server.huggingface.co/rows"
DATASET = "ccdv/pubmed-summarization"


def fetch_examples(limit):
    examples = []
    for offset in range(0, limit, 20):
        length = min(20, limit - offset)
        query = urlencode({
            "dataset": DATASET, "config": "document", "split": "test",
            "offset": offset, "length": length,
        })
        with urlopen(f"{ROWS_API}?{query}", timeout=45) as response:
            records = json.load(response)["rows"]
        if [record["row_idx"] for record in records] != list(range(offset, offset + length)):
            raise ValueError(f"Dataset returned unexpected rows at offset {offset}.")
        for record in records:
            article = record["row"]["article"]
            abstract = record["row"]["abstract"]
            if not isinstance(article, str) or not article.strip():
                raise ValueError(f"Empty article in row {record['row_idx']}.")
            if not isinstance(abstract, str) or not abstract.strip():
                raise ValueError(f"Empty abstract in row {record['row_idx']}.")
            examples.append({"article": article, "abstract": abstract})
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("data/pubmed-test.jsonl"))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    try:
        examples = fetch_examples(args.limit)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples)
    data = payload.encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print(f"Saved {len(examples)} examples to {args.output}")
    print(f"SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
