"""
compare.py

Layer 1: summary-level comparison.
Computes pairwise ROUGE-L and BERTScore matrices, flags outliers using
a dynamic mean - k*sigma threshold (k=1.5 default, floor 0.3), and
generates a consensus summary from the non-outlier sources.
"""

import numpy as np
import ollama
from itertools import combinations


def compute_rouge_scores(summaries):
    """Pairwise ROUGE-L F1. Returns n x n similarity matrix."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    n = len(summaries)
    matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                matrix[i][j] = 1.0
            elif j > i:
                score = scorer.score(summaries[i], summaries[j])
                matrix[i][j] = score["rougeL"].fmeasure
                matrix[j][i] = matrix[i][j]

    return matrix


def compute_bertscore(summaries):
    """Pairwise BERTScore F1 (roberta-large). Returns n x n similarity matrix."""
    from bert_score import score as bert_score

    n = len(summaries)
    matrix = np.zeros((n, n))

    pairs = list(combinations(range(n), 2))
    refs = [summaries[i] for i, j in pairs]
    cands = [summaries[j] for i, j in pairs]

    if refs:
        P, R, F1 = bert_score(cands, refs, lang="en", verbose=False)
        for idx, (i, j) in enumerate(pairs):
            matrix[i][j] = F1[idx].item()
            matrix[j][i] = matrix[i][j]

    for i in range(n):
        matrix[i][i] = 1.0

    return matrix


def detect_outliers(similarity_matrix, labels=None, threshold=None):
    """
    Flag outlier summaries by average pairwise similarity.
    Default threshold: mean - 1.5*std, floored at 0.3.
    """
    n = similarity_matrix.shape[0]
    if labels is None:
        labels = [f"Device {i+1}" for i in range(n)]

    avg_similarities = []
    for i in range(n):
        others = [similarity_matrix[i][j] for j in range(n) if i != j]
        avg_similarities.append(np.mean(others))

    avg_similarities = np.array(avg_similarities)

    if threshold is None:
        mean_sim = np.mean(avg_similarities)
        std_sim = np.std(avg_similarities)
        threshold = max(mean_sim - 1.5 * std_sim, 0.3)

    results = []
    for i in range(n):
        results.append({
            "index": i,
            "label": labels[i],
            "avg_similarity": round(avg_similarities[i], 4),
            "is_outlier": avg_similarities[i] < threshold,
        })

    return results, threshold


def generate_consensus(summaries, outlier_indices=None, model_name="qwen2.5-coder:3b"):
    """Generate a consensus summary from non-outlier sources."""
    if outlier_indices is None:
        outlier_indices = set()
    else:
        outlier_indices = set(outlier_indices)

    honest_summaries = [s for i, s in enumerate(summaries) if i not in outlier_indices]

    if not honest_summaries:
        return "ERROR: No honest summaries to generate consensus from."

    if len(honest_summaries) == 1:
        return honest_summaries[0]

    prompt_parts = [
        "You are a meeting verification assistant. "
        "The following summaries were produced independently by different devices "
        "recording the same meeting. They should describe the same content.\n\n"
        "Produce a single consensus summary that captures the points where "
        "the majority of summaries agree. If there are minor differences in wording, "
        "prefer the version that appears most frequently. "
        "Include: key topics, decisions made, and action items.\n\n"
    ]

    for i, summary in enumerate(honest_summaries):
        prompt_parts.append(f"--- Summary {i+1} ---\n{summary}\n\n")

    prompt_parts.append("--- Consensus Summary ---")

    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": "".join(prompt_parts)}]
    )

    return response["message"]["content"]


def print_comparison_report(summaries, labels, rouge_matrix, bert_matrix,
                            outlier_results, threshold, consensus):
    n = len(summaries)

    print("\n" + "=" * 70)
    print("MULTI-SOURCE MEETING VERIFICATION REPORT")
    print("=" * 70)

    print("\n--- Summary Lengths ---")
    for i, label in enumerate(labels):
        print(f"  {label}: {len(summaries[i].split())} words")

    print("\n--- ROUGE-L Similarity Matrix ---")
    header = "            " + "  ".join(f"{l[:8]:>8}" for l in labels)
    print(header)
    for i in range(n):
        row = f"  {labels[i][:8]:>8}  "
        row += "  ".join(f"{rouge_matrix[i][j]:>8.4f}" for j in range(n))
        print(row)

    print("\n--- BERTScore Similarity Matrix ---")
    print(header)
    for i in range(n):
        row = f"  {labels[i][:8]:>8}  "
        row += "  ".join(f"{bert_matrix[i][j]:>8.4f}" for j in range(n))
        print(row)

    print(f"\n--- Outlier Detection (threshold: {threshold:.4f}) ---")
    for r in outlier_results:
        status = "OUTLIER" if r["is_outlier"] else "OK"
        print(f"  {r['label']}: avg similarity = {r['avg_similarity']:.4f}  [{status}]")

    print(f"\n--- Consensus Summary ---")
    print(f"  {consensus}")

    print("\n" + "=" * 70)


def run_comparison(summaries, labels=None, model_name="qwen2.5-coder:3b"):
    """Full Layer 1 pipeline: similarity -> outliers -> consensus."""
    n = len(summaries)
    if labels is None:
        labels = [f"Device {i+1}" for i in range(n)]

    print("\nComputing ROUGE-L scores...")
    rouge_matrix = compute_rouge_scores(summaries)

    print("Computing BERTScore...")
    bert_matrix = compute_bertscore(summaries)

    combined_matrix = (rouge_matrix + bert_matrix) / 2

    print("Detecting outliers...")
    outlier_results, threshold = detect_outliers(combined_matrix, labels)
    outlier_indices = [r["index"] for r in outlier_results if r["is_outlier"]]

    print("Generating consensus summary...")
    consensus = generate_consensus(summaries, outlier_indices, model_name)

    print_comparison_report(
        summaries, labels, rouge_matrix, bert_matrix,
        outlier_results, threshold, consensus
    )

    return {
        "rouge_matrix": rouge_matrix,
        "bert_matrix": bert_matrix,
        "combined_matrix": combined_matrix,
        "outlier_results": outlier_results,
        "threshold": threshold,
        "outlier_indices": outlier_indices,
        "consensus": consensus,
    }
