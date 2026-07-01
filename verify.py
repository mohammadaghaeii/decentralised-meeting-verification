"""
verify.py

Layer 2: claim-level cross-verification.
For each summary, extracts atomic claims via the LLM, then matches
claims across sources using BERTScore. Each claim group is classified
as VERIFIED, MAJORITY, PARTIAL, or UNVERIFIED based on how many sources
agree.
"""

import json
import re
import numpy as np
import ollama
from bert_score import score as bert_score


def extract_claims(summary, model_name="qwen2.5-coder:3b"):
    """Extract atomic claims from a summary via the LLM. Returns list of strings."""
    prompt = """Extract all factual claims from this meeting summary.
Each claim must be:
- A single, self-contained statement
- One specific fact, decision, or action item
- Short (under 20 words)

Return ONLY a JSON array of strings. No explanation, no markdown, no numbering.
Example format: ["claim one", "claim two", "claim three"]

Summary:
""" + summary

    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": prompt}]
    )

    raw = response["message"]["content"].strip()

    claims = _parse_claims_json(raw)
    if not claims:
        claims = _parse_claims_fallback(raw)

    claims = [c.strip().strip('"').strip("'").strip("-").strip() for c in claims]
    claims = [c for c in claims if len(c) > 10]

    return claims


def _parse_claims_json(raw):
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(c) for c in parsed]
    except json.JSONDecodeError:
        pass

    match = re.search(r'\[.*?\]', raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, list):
                return [str(c) for c in parsed]
        except json.JSONDecodeError:
            pass

    return []


def _parse_claims_fallback(raw):
    lines = raw.strip().split("\n")
    claims = []
    for line in lines:
        line = line.strip()
        line = re.sub(r'^[\d]+[.)]\s*', '', line)
        line = re.sub(r'^[-*]\s*', '', line)
        line = line.strip().strip('"').strip("'")
        if len(line) > 10:
            claims.append(line)
    return claims


def compute_claim_similarity(claim1, claim2):
    """BERTScore F1 between two claims. Returns float in [0, 1]."""
    P, R, F1 = bert_score(
        [claim1], [claim2], lang="en", verbose=False,
        model_type="roberta-large"
    )
    return F1[0].item()


def match_claims_across_sources(all_claims, labels, similarity_threshold=0.75):
    """
    Match claims across sources by BERTScore. Returns a list of claim groups,
    each containing the canonical text, the per-source wording, and a status
    (VERIFIED, MAJORITY, PARTIAL, UNVERIFIED).
    """
    n_sources = len(labels)

    flat_claims = []
    for label in labels:
        for claim in all_claims[label]:
            flat_claims.append({"text": claim, "source": label})

    texts = [c["text"] for c in flat_claims]
    n = len(texts)

    if n == 0:
        return []

    sim_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if flat_claims[i]["source"] != flat_claims[j]["source"]:
                sim = compute_claim_similarity(texts[i], texts[j])
                sim_matrix[i][j] = sim
                sim_matrix[j][i] = sim

    used = set()
    claim_groups = []

    for i in range(n):
        if i in used:
            continue

        group = {
            "canonical": flat_claims[i]["text"],
            "sources": {flat_claims[i]["source"]: flat_claims[i]["text"]},
        }
        used.add(i)

        for j in range(n):
            if j in used:
                continue
            if flat_claims[j]["source"] in group["sources"]:
                continue
            if sim_matrix[i][j] >= similarity_threshold:
                group["sources"][flat_claims[j]["source"]] = flat_claims[j]["text"]
                used.add(j)

        n_agreeing = len(group["sources"])
        group["confidence"] = n_agreeing / n_sources
        group["n_agreeing"] = n_agreeing
        group["n_sources"] = n_sources
        group["agreeing_labels"] = list(group["sources"].keys())
        group["missing_labels"] = [l for l in labels if l not in group["sources"]]

        if n_agreeing == n_sources:
            group["status"] = "VERIFIED"
        elif n_agreeing >= (n_sources * 2 / 3):
            group["status"] = "MAJORITY"
        elif n_agreeing >= 2:
            group["status"] = "PARTIAL"
        else:
            group["status"] = "UNVERIFIED"

        claim_groups.append(group)

    claim_groups.sort(key=lambda g: (-g["confidence"], -g["n_agreeing"]))

    return claim_groups


def find_disputed_claims(claim_groups, labels):
    """Return claim groups with PARTIAL or UNVERIFIED status (i.e., missing sources)."""
    disputed = []
    for group in claim_groups:
        if group["status"] in ["PARTIAL", "UNVERIFIED"]:
            if group["missing_labels"]:
                disputed.append(group)
    return disputed


def generate_verification_report(claim_groups, labels):
    report = []
    report.append("=" * 70)
    report.append("CLAIM-LEVEL VERIFICATION REPORT")
    report.append("=" * 70)

    verified = [g for g in claim_groups if g["status"] == "VERIFIED"]
    majority = [g for g in claim_groups if g["status"] == "MAJORITY"]
    partial = [g for g in claim_groups if g["status"] == "PARTIAL"]
    unverified = [g for g in claim_groups if g["status"] == "UNVERIFIED"]

    report.append(f"\nTotal claims extracted: {len(claim_groups)}")
    report.append(f"  VERIFIED   (all sources agree):     {len(verified)}")
    report.append(f"  MAJORITY   (>66% sources agree):    {len(majority)}")
    report.append(f"  PARTIAL    (2+ sources agree):      {len(partial)}")
    report.append(f"  UNVERIFIED (single source only):    {len(unverified)}")

    if claim_groups:
        v_rate = (len(verified) + len(majority)) / len(claim_groups)
        report.append(f"\n  Verification rate: {v_rate:.1%}")

    report.append(f"\n--- Verified Claims ({len(verified)}) ---")
    for i, g in enumerate(verified[:10], 1):
        report.append(f"  {i}. \"{g['canonical']}\"")
        report.append(f"     Sources: {', '.join(g['agreeing_labels'])} "
                       f"({g['n_agreeing']}/{g['n_sources']})")

    if majority:
        report.append(f"\n--- Majority-Agreed Claims ({len(majority)}) ---")
        for i, g in enumerate(majority, 1):
            report.append(f"  {i}. \"{g['canonical']}\"")
            report.append(f"     Agreeing: {', '.join(g['agreeing_labels'])}")
            report.append(f"     Missing:  {', '.join(g['missing_labels'])}")

    if partial:
        report.append(f"\n--- Partially-Agreed Claims ({len(partial)}) ---")
        for i, g in enumerate(partial, 1):
            report.append(f"  {i}. \"{g['canonical']}\"")
            report.append(f"     Agreeing: {', '.join(g['agreeing_labels'])}")
            report.append(f"     Missing:  {', '.join(g['missing_labels'])}")

    if unverified:
        report.append(f"\n--- Unverified Claims ({len(unverified)}) ---")
        for i, g in enumerate(unverified, 1):
            report.append(f"  {i}. \"{g['canonical']}\"")
            report.append(f"     Source: {', '.join(g['agreeing_labels'])} ONLY")

    report.append("\n" + "=" * 70)

    return "\n".join(report)


def run_claim_verification(summaries, labels=None,
                            model_name="qwen2.5-coder:3b",
                            similarity_threshold=0.75):
    """Full Layer 2 pipeline: extract -> match -> classify -> report."""
    if labels is None:
        labels = [f"Device {i+1}" for i in range(len(summaries))]

    print("\n--- Claim Extraction ---")
    all_claims = {}
    for i, (summary, label) in enumerate(zip(summaries, labels)):
        print(f"  Extracting claims from {label}...")
        claims = extract_claims(summary, model_name)
        all_claims[label] = claims
        print(f"    Found {len(claims)} claims")

    print("\n--- Cross-Referencing Claims ---")
    claim_groups = match_claims_across_sources(
        all_claims, labels, similarity_threshold
    )
    print(f"  Found {len(claim_groups)} unique claim groups")

    disputed = find_disputed_claims(claim_groups, labels)

    report_text = generate_verification_report(claim_groups, labels)
    print(report_text)

    verified = len([g for g in claim_groups if g["status"] == "VERIFIED"])
    majority = len([g for g in claim_groups if g["status"] == "MAJORITY"])
    partial = len([g for g in claim_groups if g["status"] == "PARTIAL"])
    unverified = len([g for g in claim_groups if g["status"] == "UNVERIFIED"])
    total = len(claim_groups)

    verification_rate = (verified + majority) / total if total > 0 else 0

    return {
        "all_claims": {k: v for k, v in all_claims.items()},
        "claim_groups": [
            {
                "canonical": g["canonical"],
                "status": g["status"],
                "confidence": g["confidence"],
                "n_agreeing": g["n_agreeing"],
                "agreeing_labels": g["agreeing_labels"],
                "missing_labels": g["missing_labels"],
                "source_wordings": g["sources"],
            }
            for g in claim_groups
        ],
        "disputed_claims": [
            {
                "canonical": d["canonical"],
                "agreeing": d["agreeing_labels"],
                "missing": d["missing_labels"],
            }
            for d in disputed
        ],
        "stats": {
            "total_claims": total,
            "verified": verified,
            "majority": majority,
            "partial": partial,
            "unverified": unverified,
            "verification_rate": verification_rate,
        },
        "report": report_text,
    }
