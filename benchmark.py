"""Compare summaries on the same JSONL articles and reference abstracts."""

import argparse
import csv
import json
import os
import re
from pathlib import Path
from statistics import mean


BART = "facebook/bart-large-cnn"
BERT2BERT = "patrickvonplaten/bert2bert_cnn_daily_mail"
REVISIONS = {
    BART: "37f520fa929c961707657b28798b30c003dd100b",
    BERT2BERT: "60cef1a6c33d35ea07afb476b561ecc483df1d6f",
}
METRICS = ("rouge1", "rouge2", "rougeL")


def read_examples(path, limit):
    examples = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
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


def model_summarizer(checkpoint, device="auto"):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    revision = REVISIONS.get(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, revision=revision).to(device)
    model.eval()
    if model.config.model_type == "encoder-decoder":
        model.generation_config.decoder_start_token_id = tokenizer.cls_token_id
        model.generation_config.eos_token_id = tokenizer.sep_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id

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
            print(f"Running {method} on {len(examples)} examples", flush=True)
            summarize = make_summarizer()
            scores = {name: [] for name in METRICS}
            for position, (example_id, article, abstract) in enumerate(examples, 1):
                summary = summarize(article)
                result = scorer.score(abstract, summary)
                sample_scores = {name: result[name].fmeasure for name in METRICS}
                for name in METRICS:
                    scores[name].append(sample_scores[name])
                predictions.write(
                    json.dumps({
                        "id": example_id, "method": method, "summary": summary,
                        "scores": sample_scores,
                    })
                    + "\n"
                )
                if position % 10 == 0:
                    print(f"{method}: {position}/{len(examples)}", flush=True)
            writer.writerow(
                [method, len(examples), *(f"{mean(scores[name]):.6f}" for name in METRICS)]
            )
            metrics.flush()
            predictions.flush()
            del summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--transformers", action="store_true", help="evaluate pretrained checkpoints")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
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
            ("bart-cnn", lambda: model_summarizer(BART, args.device)),
            ("bert2bert-cnn-dm", lambda: model_summarizer(BERT2BERT, args.device)),
        ]
    if args.finetuned is not None:
        if not (args.finetuned / "config.json").is_file():
            parser.error("--finetuned must point to a saved Hugging Face model directory")
        summarizers.append(("bert2bert-pubmed", lambda: model_summarizer(args.finetuned, args.device)))
    run_evaluation(examples, summarizers, args.output)


if __name__ == "__main__":
    main()
