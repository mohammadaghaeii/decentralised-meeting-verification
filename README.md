# Decentralised Meeting Verification — Source Code

Source code accompanying the MSc dissertation:

**"Decentralised Meeting Verification: Evaluating Multi-Source Transcript Fusion in a Local Privacy-Preserving NLP Pipeline"**

## Module structure

| File | Purpose |
| --- | --- |
| `pipeline.py` | Audio → transcript → summary (Whisper, pyannote, Ollama). |
| `compare.py` | Layer 1: summary-level ROUGE-L + BERTScore comparison and consensus. |
| `verify.py` | Layer 2: claim-level decompose-then-cross-verify. |
| `main.py` | CLI entry point for a single experiment. |
| `run_experiments.py` | Multi-run orchestrator across all configurations and tampering scenarios. |
| `run_parallel.py` | Runs `run_experiments.py` on two meetings concurrently. |
| `download_ami.py` | AMI Meeting Corpus downloader. |

These files are described in Appendix A of the report.

## Reproducing the experiments

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Pull the LLM via Ollama (https://ollama.com)
ollama pull qwen2.5-coder:3b

# 3. Download the headset recordings for one meeting
python download_ami.py --meeting ES2008a

# 4. Run all experiments on that meeting (5 runs per condition)
python run_experiments.py --folder ami_data/ES2008a/audio/ --runs 5

# 5. (Optional) Process two meetings in parallel
python run_parallel.py ami_data/ES2008a/audio/ ami_data/IS1009a/audio/ --runs 5
```

The ten AMI meetings used in the report's evaluation:
ES2008a, IS1009a, TS3003a, IS1003a, ES2014a, IS1004a, TS3008a, ES2015a, TS3009a, IS1006b.

## Environment

- Python 3.12
- Whisper and pyannote use MPS (Apple Silicon) or CUDA when available, with a CPU fallback
- Ollama for local LLM inference
- No cloud APIs

Output JSON files (`comparison_results_*.json`) contain similarity matrices, claim groups, per-run detection outcomes, and the consensus summary for each experimental condition.
