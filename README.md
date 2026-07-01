# Decentralised Meeting Verification

**A local, privacy-preserving NLP pipeline that detects tampering in AI-generated
meeting summaries by cross-verifying independent recordings of the same meeting.**

MSc Data Science dissertation project (University of Westminster, 2026).
Statistical evaluation across 600 experimental conditions.

---

## The problem

Every AI meeting tool — Otter.ai, Fireflies, Zoom AI Companion — processes a meeting
at a single location. That single point can hallucinate, be tampered with, or leak
private audio. If the official summary is wrong, no participant can prove it.

## The idea

Give each participant a device that runs the **same** local pipeline on its **own**
recording, then cross-check the resulting summaries. Genuine summaries of the same
meeting should agree; a tampered one won't. No audio ever leaves any device.

The design borrows the core intuition of **Byzantine fault tolerance** — that agreement
among independent, redundant sources is evidence of correctness — and applies it to
meeting records rather than distributed consensus protocols.

## How it works

```
Audio → Diarisation (pyannote) → Transcription (Whisper) → Summary (Qwen2.5 via Ollama)
                                                                      |
                        +---------------------------------------------+
                        |                                             |
                        v                                             v
   Layer 1: summary-level                          Layer 2: claim-level
   ROUGE-L + BERTScore similarity,                 LLM claim extraction, cross-source
   outlier detection via a dynamic                 matching (BERTScore), four-tier
   mu - k*sigma threshold                          VERIFIED / MAJORITY / PARTIAL / UNVERIFIED
```

Layer 2 — extending the *decompose-then-verify* paradigm (FActScore, SAFE, VeriScore)
to **cross-source** verification — is the project's novel contribution.

## Key results

Evaluated on 10 AMI meetings x 3 tampering scenarios x 3 configurations x 5 repetitions
= **600 experimental conditions**, with Wilson confidence intervals, McNemar's exact
test, and Cohen's h.

- The combined system reached **+20.7pp discrimination** (64.7% detection at 44.0%
  false-positive rate) at meeting-integrity level — significant at p = 1.2 x 10^-7.
- **Honest negative result:** claim-level *attribution* (which device was tampered)
  proved unreliable at 3B-parameter scale. I diagnosed this, ran three architectural
  redesigns to rule out alternative explanations, and documented it transparently.
  The analysis points to transcript-level ROVER-style alignment as the fix.

The system is best understood as a meeting-**integrity monitor**, not a
tamper-**attribution** tool — a conclusion the evaluation supports rather than assumes.

## Stack

Python 3.12 · Whisper · pyannote.audio 3.1 · Ollama / Qwen2.5-coder:3b · bert-score
(RoBERTa-large) · rouge-score · PyTorch (Apple Silicon MPS). Fully local — no cloud APIs.

## Repository

| File | Purpose |
| --- | --- |
| `pipeline.py` | Audio -> transcript -> summary |
| `compare.py` | Layer 1: summary-level similarity + consensus |
| `verify.py` | Layer 2: claim-level cross-verification |
| `main.py` | Single-experiment CLI |
| `run_experiments.py` | Multi-run statistical orchestrator |
| `run_parallel.py` | Concurrent two-meeting processing |
| `download_ami.py` | AMI corpus downloader |

## Reproducing

```bash
pip install -r requirements.txt
ollama pull qwen2.5-coder:3b
python download_ami.py --meeting ES2008a
python run_experiments.py --folder ami_data/ES2008a/audio/ --runs 5
```

Requires a HuggingFace account and access token for the gated
`pyannote/speaker-diarization-3.1` model (set up locally; never commit your token).

## Note

Dissertation code, published after submission. The AMI Meeting Corpus (Carletta, 2007)
is used under CC BY 4.0; audio is downloaded at runtime rather than redistributed here.
