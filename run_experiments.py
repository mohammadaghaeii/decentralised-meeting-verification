"""
run_experiments.py

Compares three verification configurations across the AMI Meeting Corpus:
  A: Layer 1 only (summary-level ROUGE + BERTScore)
  B: Layer 2 only (claim-level cross-verification)
  C: Combined (Layer 1 + Layer 2)

Each tampering scenario is run N times; reported metrics are mean +/- std
over runs. Layer 1 is also evaluated at three outlier thresholds (1.0sigma,
1.5sigma, 2.0sigma).

Usage:
    python run_experiments.py --folder ami_data/ES2008a/audio/ --runs 5
"""

import os
import sys
import json
import argparse
import numpy as np
from datetime import datetime
from collections import defaultdict
from pipeline import process_recording, load_models, summarise
from compare import (compute_rouge_scores, compute_bertscore,
                     detect_outliers, generate_consensus)
from verify import run_claim_verification


def tamper_transcript(transcript, method="omit"):
    lines = transcript.strip().split("\n")
    if method == "omit":
        return "\n".join(lines[:len(lines) * 3 // 5])
    elif method == "alter":
        altered = transcript
        for old, new in [("agreed", "disagreed"), ("approved", "rejected"),
                          ("yes", "no"), ("deadline", "suggestion"),
                          ("must", "could"), ("will", "might"),
                          ("decided", "considered")]:
            altered = altered.replace(old, new)
        return altered
    elif method == "fabricate":
        fabricated = [
            "SPEAKER_00: I think we should cancel the entire project.",
            "SPEAKER_01: I agree, this is not worth pursuing anymore.",
            "SPEAKER_00: Let's redirect all budget to marketing instead.",
            "SPEAKER_02: The client has already been informed of the cancellation.",
        ]
        return "\n".join(lines + fabricated)
    return transcript


def evaluate_config_a(summaries, labels, llm_model, tamper_index=None,
                     std_multipliers=(1.0, 1.5, 2.0)):
    """Layer 1 with threshold sensitivity at k = 1.0, 1.5, 2.0."""
    rouge_matrix = compute_rouge_scores(summaries)
    bert_matrix = compute_bertscore(summaries)
    combined = (rouge_matrix + bert_matrix) / 2

    n = len(summaries)
    avg_sims = []
    for i in range(n):
        others = [combined[i][j] for j in range(n) if i != j]
        avg_sims.append(float(np.mean(others)))

    mean_sim = float(np.mean(avg_sims))
    std_sim = float(np.std(avg_sims))

    threshold_results = {}
    for mult in std_multipliers:
        threshold = max(mean_sim - mult * std_sim, 0.3)
        flagged = [i for i, s in enumerate(avg_sims) if s < threshold]
        detected = len(flagged) > 0
        correct = (tamper_index in flagged) if tamper_index is not None else None
        threshold_results[f"std_{mult}"] = {
            "threshold": threshold,
            "flagged_indices": flagged,
            "flagged_devices": [labels[i] for i in flagged],
            "detected": detected,
            "correct_detection": correct,
        }

    default = threshold_results["std_1.5"]
    consensus = generate_consensus(summaries, default["flagged_indices"], llm_model)

    return {
        "config": "A_layer1_only",
        "rouge_matrix": rouge_matrix.tolist(),
        "bert_matrix": bert_matrix.tolist(),
        "avg_similarities": avg_sims,
        "mean_sim": mean_sim,
        "std_sim": std_sim,
        "threshold_sensitivity": threshold_results,
        "flagged_devices": default["flagged_devices"],
        "flagged_indices": default["flagged_indices"],
        "detected": default["detected"],
        "correct_detection": default["correct_detection"],
        "consensus": consensus,
    }


def evaluate_config_b(summaries, labels, llm_model, tamper_index=None):
    """Layer 2 with per-device dispute counts."""
    claim_results = run_claim_verification(summaries, labels, llm_model)

    device_dispute_counts = {label: 0 for label in labels}
    for cg in claim_results["claim_groups"]:
        if cg["status"] in ["PARTIAL", "UNVERIFIED"]:
            for src in cg["agreeing_labels"]:
                device_dispute_counts[src] += 1

    dispute_values = list(device_dispute_counts.values())
    if max(dispute_values) > 0:
        mean_d = np.mean(dispute_values)
        std_d = np.std(dispute_values) if np.std(dispute_values) > 0 else 0.5
        threshold = mean_d + std_d
        flagged = [labels.index(label) for label, count in device_dispute_counts.items()
                   if count > threshold]
    else:
        flagged = []

    detected = len(flagged) > 0 or len(claim_results["disputed_claims"]) > 0

    correct = None
    if tamper_index is not None:
        if tamper_index in flagged:
            correct = True
        elif len(claim_results["disputed_claims"]) > 0:
            tampered_label = labels[tamper_index]
            correct = any(
                tampered_label in d["agreeing"] or tampered_label in d["missing"]
                for d in claim_results["disputed_claims"]
            )
        else:
            correct = False

    return {
        "config": "B_layer2_only",
        "flagged_devices": [labels[i] for i in flagged],
        "flagged_indices": flagged,
        "detected": detected,
        "correct_detection": correct,
        "device_dispute_counts": device_dispute_counts,
        "disputed_claims_count": len(claim_results["disputed_claims"]),
        "verification_rate": claim_results["stats"]["verification_rate"],
        "claim_stats": claim_results["stats"],
        "claim_groups": claim_results["claim_groups"],
        "disputed_claims": claim_results["disputed_claims"],
    }


def evaluate_config_c(config_a_result, config_b_result, labels, tamper_index=None):
    """Union of Layer 1 and Layer 2 flags."""
    flagged_a = set(config_a_result["flagged_indices"])
    flagged_b = set(config_b_result["flagged_indices"])
    flagged_combined = sorted(flagged_a | flagged_b)

    detected = (len(flagged_combined) > 0 or
                config_b_result["disputed_claims_count"] > 0)

    correct = None
    if tamper_index is not None:
        if tamper_index in flagged_combined:
            correct = True
        elif config_b_result["disputed_claims_count"] > 0:
            tampered_label = labels[tamper_index]
            correct = any(
                tampered_label in d["agreeing"] or tampered_label in d["missing"]
                for d in config_b_result["disputed_claims"]
            )
        else:
            correct = False

    return {
        "config": "C_combined",
        "flagged_devices": [labels[i] for i in flagged_combined],
        "flagged_indices": flagged_combined,
        "detected": detected,
        "correct_detection": correct,
    }


def aggregate_runs(runs):
    if not runs:
        return {}

    detected_count = sum(1 for r in runs if r["detected"])
    correct_count = sum(1 for r in runs if r.get("correct_detection") is True)
    total = len(runs)

    agg = {
        "n_runs": total,
        "detection_rate": detected_count / total,
        "correct_detection_rate": correct_count / total if any(
            r.get("correct_detection") is not None for r in runs) else None,
    }

    if "verification_rate" in runs[0]:
        v_rates = [r["verification_rate"] for r in runs]
        agg["verification_rate_mean"] = float(np.mean(v_rates))
        agg["verification_rate_std"] = float(np.std(v_rates))

        d_counts = [r["disputed_claims_count"] for r in runs]
        agg["disputed_claims_mean"] = float(np.mean(d_counts))
        agg["disputed_claims_std"] = float(np.std(d_counts))

        all_devices = set()
        for r in runs:
            all_devices.update(r["device_dispute_counts"].keys())
        per_device_means = {}
        per_device_stds = {}
        for dev in all_devices:
            vals = [r["device_dispute_counts"].get(dev, 0) for r in runs]
            per_device_means[dev] = float(np.mean(vals))
            per_device_stds[dev] = float(np.std(vals))
        agg["per_device_dispute_mean"] = per_device_means
        agg["per_device_dispute_std"] = per_device_stds

    return agg


def run_all_experiments(audio_folder, whisper_size="base",
                       llm_model="qwen2.5-coder:3b", n_runs=3):
    extensions = (".wav", ".mp3", ".flac")
    audio_files = sorted([
        os.path.join(audio_folder, f) for f in os.listdir(audio_folder)
        if f.lower().endswith(extensions) and "Mix" not in f
    ])

    if len(audio_files) < 2:
        print(f"ERROR: Found only {len(audio_files)} audio files")
        sys.exit(1)

    print(f"Found {len(audio_files)} recordings")
    for f in audio_files:
        print(f"  - {os.path.basename(f)}")
    print(f"Running each experiment {n_runs} times")

    labels = [f"Headset-{i}" for i in range(len(audio_files))]
    load_models(whisper_size)

    print("\n" + "=" * 70)
    print("STEP 1: PIPELINE PROCESSING")
    print("=" * 70)

    pipeline_results = []
    for audio_path in audio_files:
        result = process_recording(audio_path, whisper_size, llm_model)
        pipeline_results.append(result)

    transcripts = {labels[i]: r["transcript"] for i, r in enumerate(pipeline_results)}

    print("\n" + "=" * 70)
    print(f"STEP 2: HONEST SUMMARIES ({n_runs} runs)")
    print("=" * 70)

    honest_summaries_per_run = []
    for run_idx in range(n_runs):
        print(f"  Run {run_idx + 1}/{n_runs}")
        run_summaries = []
        for r in pipeline_results:
            run_summaries.append(summarise(r["transcript"], llm_model))
        honest_summaries_per_run.append(run_summaries)

    experiments = [
        {"name": "baseline_honest", "tamper_index": None, "tamper_method": None},
        {"name": "tamper_omit", "tamper_index": len(audio_files) - 1, "tamper_method": "omit"},
        {"name": "tamper_alter", "tamper_index": len(audio_files) - 1, "tamper_method": "alter"},
        {"name": "tamper_fabricate", "tamper_index": len(audio_files) - 1, "tamper_method": "fabricate"},
    ]

    all_experiment_results = []

    for exp in experiments:
        print(f"\n{'#' * 70}")
        print(f"EXPERIMENT: {exp['name']} -- {n_runs} runs")
        print(f"{'#' * 70}")

        runs_a, runs_b, runs_c = [], [], []

        for run_idx in range(n_runs):
            print(f"\n  --- Run {run_idx + 1}/{n_runs} ---")
            summaries = list(honest_summaries_per_run[run_idx])

            if exp["tamper_index"] is not None:
                idx = exp["tamper_index"]
                tampered = tamper_transcript(
                    pipeline_results[idx]["transcript"], exp["tamper_method"]
                )
                summaries[idx] = summarise(tampered, llm_model)

            result_a = evaluate_config_a(summaries, labels, llm_model,
                                         exp["tamper_index"])
            runs_a.append(result_a)

            result_b = evaluate_config_b(summaries, labels, llm_model,
                                         exp["tamper_index"])
            runs_b.append(result_b)

            result_c = evaluate_config_c(result_a, result_b, labels,
                                         exp["tamper_index"])
            runs_c.append(result_c)

            print(f"    A: detected={result_a['detected']}, "
                  f"correct={result_a['correct_detection']}")
            print(f"    B: detected={result_b['detected']}, "
                  f"correct={result_b['correct_detection']}, "
                  f"disputes={result_b['disputed_claims_count']}, "
                  f"vrate={result_b['verification_rate']:.1%}")
            print(f"    C: detected={result_c['detected']}, "
                  f"correct={result_c['correct_detection']}")

        exp_result = {
            "experiment": exp["name"],
            "tamper_index": exp["tamper_index"],
            "tamper_method": exp["tamper_method"],
            "n_runs": n_runs,
            "config_a_runs": runs_a,
            "config_b_runs": runs_b,
            "config_c_runs": runs_c,
            "config_a_aggregate": aggregate_runs(runs_a),
            "config_b_aggregate": aggregate_runs(runs_b),
            "config_c_aggregate": aggregate_runs(runs_c),
        }
        all_experiment_results.append(exp_result)

    print("\n" + "=" * 100)
    print("RESULTS SUMMARY")
    print("=" * 100)
    print(f"\n{'Experiment':<22} {'A (L1)':<22} {'B (L2)':<35} {'C (Combined)':<22}")
    print("-" * 100)

    for r in all_experiment_results:
        name = r["experiment"]
        a = r["config_a_aggregate"]
        b = r["config_b_aggregate"]
        c = r["config_c_aggregate"]

        if r["tamper_index"] is not None:
            a_str = f"correct {a['correct_detection_rate']:.0%} ({int(a['correct_detection_rate']*r['n_runs'])}/{r['n_runs']})"
            b_str = f"correct {b['correct_detection_rate']:.0%}, disputes {b['disputed_claims_mean']:.1f}+-{b['disputed_claims_std']:.1f}"
            c_str = f"correct {c['correct_detection_rate']:.0%}"
        else:
            a_str = f"FP rate {a['detection_rate']:.0%}"
            b_str = f"vrate {b['verification_rate_mean']:.1%}+-{b['verification_rate_std']:.1%}, disputes {b['disputed_claims_mean']:.1f}"
            c_str = f"FP rate {c['detection_rate']:.0%}"

        print(f"  {name:<20} {a_str:<22} {b_str:<35} {c_str:<22}")

    print("\n" + "=" * 100)
    print("PER-DEVICE DISPUTE COUNTS")
    print("=" * 100)
    print(f"\n{'Experiment':<22}", end="")
    for label in labels:
        print(f" {label:<14}", end="")
    print(f" {'tampered':<10}")
    print("-" * 100)
    for r in all_experiment_results:
        b_agg = r["config_b_aggregate"]
        means = b_agg.get("per_device_dispute_mean", {})
        stds = b_agg.get("per_device_dispute_std", {})
        tamp = labels[r["tamper_index"]] if r["tamper_index"] is not None else "none"
        print(f"  {r['experiment']:<20}", end="")
        for label in labels:
            m = means.get(label, 0)
            s = stds.get(label, 0)
            print(f" {m:>5.1f}+-{s:<5.1f}", end="")
        print(f" {tamp:<10}")

    print("\n" + "=" * 100)
    print("LAYER 1 THRESHOLD SENSITIVITY")
    print("=" * 100)
    for r in all_experiment_results:
        if r["tamper_index"] is None:
            continue
        print(f"\nExperiment: {r['experiment']}")
        for mult in ("std_1.0", "std_1.5", "std_2.0"):
            correct_count = sum(1 for run in r["config_a_runs"]
                                if run["threshold_sensitivity"][mult]["correct_detection"])
            detected_count = sum(1 for run in r["config_a_runs"]
                                 if run["threshold_sensitivity"][mult]["detected"])
            print(f"  {mult}: detected {detected_count}/{r['n_runs']}, "
                  f"correct {correct_count}/{r['n_runs']}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = {
        "timestamp": timestamp,
        "config": {
            "audio_folder": audio_folder,
            "num_recordings": len(audio_files),
            "audio_files": audio_files,
            "whisper_model": whisper_size,
            "llm_model": llm_model,
            "n_runs": n_runs,
        },
        "transcripts": transcripts,
        "experiments": all_experiment_results,
    }

    output_path = f"comparison_results_multirun_{timestamp}.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\nResults saved: {output_path}")
    return output


def main():
    parser = argparse.ArgumentParser(description="Multi-run comparative experiments")
    parser.add_argument("--folder", type=str, required=True,
                        help="Folder with audio files")
    parser.add_argument("--whisper", type=str, default="base",
                        choices=["tiny", "base", "small", "medium"])
    parser.add_argument("--llm", type=str, default="qwen2.5-coder:3b")
    parser.add_argument("--runs", type=int, default=3,
                        help="Number of runs per experiment")
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        print(f"ERROR: Folder not found: {args.folder}")
        sys.exit(1)

    run_all_experiments(args.folder, args.whisper, args.llm, args.runs)


if __name__ == "__main__":
    main()
