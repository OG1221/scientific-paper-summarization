"""Compare summaries on the same JSONL articles and reference abstracts."""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean


BART = "facebook/bart-large-cnn"
BERT2BERT = "patrickvonplaten/bert2bert_cnn_daily_mail"
METRICS = ("rouge1", "rouge2", "rougeL")


def read_examples(path, limit):
    examples = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("article", "abstract"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"{path}:{line_number}: expected non-empty {key}")
            examples.append((line_number, row["article"], row["abstract"]))
            if len(examples) == limit:
                break
    if not examples:
        raise ValueError("The evaluation set is empty.")
    return examples


def shorten(article):
    return " ".join(re.split(r"(?<=[.!?])\s+", article.strip(), maxsplit=3)[:3])


def model_summarizer(checkpoint):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).to(device)
    model.eval()

    def generate(article):
        inputs = tokenizer(article, truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            output = model.generate(
                **inputs.to(device), max_new_tokens=96, min_new_tokens=12, num_beams=4
            )
        return tokenizer.decode(output[0], skip_special_tokens=True)

    return generate


def run_evaluation(examples, summarizers, output):
    from rouge_score.rouge_scorer import RougeScorer

    scorer = RougeScorer(METRICS, use_stemmer=True)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as predictions, (
        output / "metrics.csv"
    ).open("w", encoding="utf-8", newline="") as metrics:
        writer = csv.writer(metrics)
        writer.writerow(["method", "examples", *METRICS])
        for method, make_summarizer in summarizers:
            summarize = make_summarizer()
            scores = {name: [] for name in METRICS}
            for example_id, article, abstract in examples:
                summary = summarize(article)
                result = scorer.score(abstract, summary)
                for name in METRICS:
                    scores[name].append(result[name].fmeasure)
                predictions.write(
                    json.dumps({"id": example_id, "method": method, "summary": summary})
                    + "\n"
                )
            writer.writerow(
                [method, len(examples), *(f"{mean(scores[name]):.6f}" for name in METRICS)]
            )
            del summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--transformers", action="store_true", help="evaluate pretrained checkpoints")
    parser.add_argument("--finetuned", type=Path, help="directory with the fine-tuned checkpoint")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    try:
        examples = read_examples(args.input, args.limit)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    summarizers = [("lead-3", lambda: shorten)]
    if args.transformers:
        summarizers += [
            ("bart-cnn", lambda: model_summarizer(BART)),
            ("bert2bert-cnn-dm", lambda: model_summarizer(BERT2BERT)),
        ]
    if args.finetuned is not None:
        if not (args.finetuned / "config.json").is_file():
            parser.error("--finetuned must point to a saved Hugging Face model directory")
        summarizers.append(("bert2bert-pubmed", lambda: model_summarizer(args.finetuned)))
    run_evaluation(examples, summarizers, args.output)


if __name__ == "__main__":
    main()
