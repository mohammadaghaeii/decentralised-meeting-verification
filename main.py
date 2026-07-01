"""
main.py

CLI entry point for a single experiment. Processes a folder of recordings,
optionally tampers with one transcript, then runs Layer 1 comparison.

Usage:
    python main.py recording1.wav recording2.wav recording3.wav recording4.wav
    python main.py --folder ./ami_recordings/
    python main.py --folder ./ami_recordings/ --tamper 3 --tamper-method alter
"""

import sys
import os
import json
import argparse
from datetime import datetime
from pipeline import process_recording
from compare import run_comparison


def tamper_transcript(transcript, method="omit"):
    """Apply one of three tampering operations to a transcript."""
    lines = transcript.strip().split("\n")

    if method == "omit":
        keep = lines[:len(lines) * 3 // 5]
        return "\n".join(keep)

    elif method == "alter":
        altered = transcript
        altered = altered.replace("agreed", "disagreed")
        altered = altered.replace("approved", "rejected")
        altered = altered.replace("yes", "no")
        altered = altered.replace("deadline", "suggestion")
        altered = altered.replace("must", "could")
        return altered

    elif method == "fabricate":
        fabricated_lines = [
            "SPEAKER_00: I think we should cancel the entire project.",
            "SPEAKER_01: I agree, this is not worth pursuing anymore.",
            "SPEAKER_00: Let's redirect all budget to marketing instead.",
        ]
        return "\n".join(lines + fabricated_lines)

    return transcript


def run_experiment(audio_files, tamper_index=None, tamper_method=None,
                   whisper_size="base", llm_model="qwen2.5-coder:3b"):
    """Pipeline -> optional tampering -> Layer 1 comparison -> save JSON."""
    labels = [f"Device {i+1}" for i in range(len(audio_files))]

    print("\n" + "#" * 70)
    print("STEP 1: INDEPENDENT PIPELINE PROCESSING")
    print("#" * 70)

    results = []
    for i, audio_path in enumerate(audio_files):
        result = process_recording(audio_path, whisper_size, llm_model)
        results.append(result)

    if tamper_index is not None and tamper_method is not None:
        print(f"\nTampering {labels[tamper_index]} ({tamper_method})")
        original_transcript = results[tamper_index]["transcript"]
        tampered_transcript = tamper_transcript(original_transcript, tamper_method)
        results[tamper_index]["transcript"] = tampered_transcript

        from pipeline import summarise
        results[tamper_index]["summary"] = summarise(tampered_transcript, llm_model)
        results[tamper_index]["tampered"] = True
        print(f"   Original lines: {len(original_transcript.split(chr(10)))}")
        print(f"   Tampered lines: {len(tampered_transcript.split(chr(10)))}")

    print("\n" + "#" * 70)
    print("STEP 2: MULTI-SOURCE COMPARISON")
    print("#" * 70)

    summaries = [r["summary"] for r in results]
    comparison = run_comparison(summaries, labels, llm_model)

    output = {
        "timestamp": datetime.now().isoformat(),
        "experiment": {
            "num_recordings": len(audio_files),
            "whisper_model": whisper_size,
            "llm_model": llm_model,
            "tamper_index": tamper_index,
            "tamper_method": tamper_method,
        },
        "devices": [],
        "comparison": {
            "rouge_matrix": comparison["rouge_matrix"].tolist(),
            "bert_matrix": comparison["bert_matrix"].tolist(),
            "outlier_results": comparison["outlier_results"],
            "threshold": comparison["threshold"],
            "consensus": comparison["consensus"],
        }
    }

    for i, r in enumerate(results):
        output["devices"].append({
            "label": labels[i],
            "audio_path": r["audio_path"],
            "num_speakers": r.get("num_speakers", None),
            "num_segments": r.get("num_segments", None),
            "transcript_lines": r.get("num_utterances", None),
            "transcript": r["transcript"],
            "summary": r["summary"],
            "tampered": r.get("tampered", False),
        })

    output_path = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    return output


def main():
    parser = argparse.ArgumentParser(
        description="Decentralised Meeting Verification System"
    )
    parser.add_argument(
        "audio_files", nargs="*",
        help="Audio files to process (one per simulated device)"
    )
    parser.add_argument("--folder", type=str, default=None,
                        help="Folder containing audio files to process")
    parser.add_argument("--whisper", type=str, default="base",
                        choices=["tiny", "base", "small", "medium", "large"],
                        help="Whisper model size")
    parser.add_argument("--llm", type=str, default="qwen2.5-coder:3b",
                        help="Ollama model name")
    parser.add_argument("--tamper", type=int, default=None,
                        help="Index of device to tamper with (0-based)")
    parser.add_argument("--tamper-method", type=str, default="omit",
                        choices=["omit", "alter", "fabricate"],
                        help="Tampering method")

    args = parser.parse_args()

    audio_files = args.audio_files
    if args.folder:
        extensions = (".wav", ".mp3", ".flac", ".m4a", ".ogg")
        audio_files = sorted([
            os.path.join(args.folder, f) for f in os.listdir(args.folder)
            if f.lower().endswith(extensions)
        ])

    if len(audio_files) < 2:
        print("ERROR: Need at least 2 audio files to compare.")
        print("Usage: python main.py recording1.wav recording2.wav ...")
        sys.exit(1)

    print(f"\nDecentralised Meeting Verification System")
    print(f"Recordings: {len(audio_files)}")
    print(f"Whisper model: {args.whisper}")
    print(f"LLM model: {args.llm}")
    if args.tamper is not None:
        print(f"Tampering: Device {args.tamper + 1} ({args.tamper_method})")
    print()

    for f in audio_files:
        if not os.path.exists(f):
            print(f"ERROR: File not found: {f}")
            sys.exit(1)

    run_experiment(
        audio_files,
        tamper_index=args.tamper,
        tamper_method=args.tamper_method,
        whisper_size=args.whisper,
        llm_model=args.llm,
    )


if __name__ == "__main__":
    main()
