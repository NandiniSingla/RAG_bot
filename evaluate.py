"""
Evaluation & monitoring harness for the RAG pipeline (spec section 8).

Measures, over a labeled query set:
  - Latency: mean / p50 / p95 for retrieval, rerank, generation, and total
  - Retrieval quality: Recall@k and MRR against known-relevant (pdf, page) pairs
  - Citation accuracy: fraction of returned sources that match a ground-truth source
  - A simple heuristic hallucination flag: did the model claim "not in context"
    on a question that does have ground-truth sources (or vice versa)

Usage:
    1. Create an eval set (see eval_set.example.json for the format).
    2. python evaluate.py --eval-set eval_set.json

This does NOT replace human review of hallucinations -- the heuristic only
catches the cheap, obvious cases (e.g. model claims no info exists when
ground-truth sources were retrieved, or model answers confidently with zero
retrieved/cited sources).
"""

import json
import argparse
import statistics
from pathlib import Path

from rag_app import retrieve, rerank, answer_query, TOP_K_RETRIEVE, TOP_N_RERANK


def _source_key(pdf_name, page):
    return f"{pdf_name}::{page}"


def recall_at_k_and_mrr(retrieved_meta, relevant_keys, k):
    """retrieved_meta: list of {'pdf_name', 'page'} in rank order.
    relevant_keys: set of ground-truth 'pdf::page' keys for this query."""
    hit_rank = None
    for rank, m in enumerate(retrieved_meta[:k], start=1):
        key = _source_key(m["pdf_name"], m["page"])
        if key in relevant_keys:
            hit_rank = rank
            break

    recall = 1.0 if hit_rank is not None else 0.0
    mrr = 1.0 / hit_rank if hit_rank is not None else 0.0
    return recall, mrr


def citation_accuracy(answer_sources, relevant_keys):
    """Fraction of the sources the system cited that are actually
    ground-truth relevant. Returns None if nothing was cited."""
    if not answer_sources:
        return None

    correct = 0
    for s in answer_sources:
        # answer_sources look like "name.pdf (Page 12)"
        if "(Page " in s:
            name = s.split(" (Page ")[0]
            page = s.split("(Page ")[1].rstrip(")")
            key = _source_key(name, page)
            if key in relevant_keys:
                correct += 1

    return correct / len(answer_sources)


def looks_like_no_info_response(answer_text):
    markers = [
        "unavailable", "not available", "no information",
        "cannot find", "couldn't find", "not provided in the context",
        "context does not", "context doesn't",
    ]
    lowered = answer_text.lower()
    return any(m in lowered for m in markers)


def run_eval(eval_set_path):
    eval_set = json.loads(Path(eval_set_path).read_text())

    latencies = {"retrieval_s": [], "rerank_s": [], "generation_s": [], "total_s": []}
    recalls, mrrs, citation_accs = [], [], []
    possible_hallucinations = []

    for i, item in enumerate(eval_set, start=1):
        query = item["query"]
        relevant_keys = {
            _source_key(r["pdf_name"], r["page"]) for r in item.get("relevant_sources", [])
        }

        # Retrieval-only metrics (pre-rerank, at configured top_k)
        retrieved = retrieve(query, top_k=TOP_K_RETRIEVE)
        retrieved_meta = [d["meta"] for d in retrieved]
        recall, mrr = recall_at_k_and_mrr(retrieved_meta, relevant_keys, TOP_N_RERANK)
        recalls.append(recall)
        mrrs.append(mrr)

        # Full pipeline (includes generation + real latency)
        result = answer_query(query)

        for k, v in result["timings"].items():
            latencies.setdefault(k, []).append(v)

        acc = citation_accuracy(result["sources"], relevant_keys)
        if acc is not None:
            citation_accs.append(acc)

        no_info_claimed = looks_like_no_info_response(result["answer"])
        if no_info_claimed and relevant_keys and recall > 0:
            possible_hallucinations.append({
                "query": query,
                "issue": "Model claimed no info despite relevant context being retrieved",
            })
        elif not no_info_claimed and not relevant_keys:
            possible_hallucinations.append({
                "query": query,
                "issue": "Model answered confidently with no ground-truth sources defined",
            })

        print(f"[{i}/{len(eval_set)}] {query!r} -> recall@{TOP_N_RERANK}={recall} "
              f"mrr={mrr:.2f} total={result['timings'].get('total_s', 0):.2f}s")

    def summarize(values):
        if not values:
            return {"mean": None, "p50": None, "p95": None}
        values = sorted(values)
        return {
            "mean": round(statistics.mean(values), 3),
            "p50": round(statistics.median(values), 3),
            "p95": round(values[min(len(values) - 1, int(len(values) * 0.95))], 3),
        }

    report = {
        "n_queries": len(eval_set),
        "latency": {k: summarize(v) for k, v in latencies.items()},
        f"recall_at_{TOP_N_RERANK}": round(statistics.mean(recalls), 3) if recalls else None,
        "mrr": round(statistics.mean(mrrs), 3) if mrrs else None,
        "citation_accuracy": round(statistics.mean(citation_accs), 3) if citation_accs else None,
        "possible_hallucinations": possible_hallucinations,
    }

    print("\n=== Evaluation report ===")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", type=str, default="eval_set.json",
                         help="Path to a JSON file of labeled queries (see eval_set.example.json)")
    args = parser.parse_args()
    run_eval(args.eval_set)
