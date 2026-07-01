"""
download_ami.py

Downloads the four individual headset recordings for a single AMI
Meeting Corpus session, plus (optionally) the headset-mix audio and
the public annotation set.

Usage:
    python download_ami.py
    python download_ami.py --meeting ES2008a
    python download_ami.py --meeting ES2008a --with-mix --with-annotations
"""

import os
import argparse
import urllib.request
import sys


AMI_AUDIO_BASE = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"
AMI_ANNOTATIONS_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"

RECOMMENDED_MEETINGS = ["ES2008a", "ES2004a", "ES2014a", "IS1009a"]


def download_file(url, dest_path):
    if os.path.exists(dest_path):
        print(f"  Already exists: {dest_path}")
        return True

    print(f"  Downloading: {url}")
    try:
        urllib.request.urlretrieve(url, dest_path)
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"  Saved: {dest_path} ({size_mb:.1f} MB)")
        return True
    except Exception as e:
        print(f"  ERROR downloading {url}: {e}")
        return False


def download_meeting_headsets(meeting_id, output_dir="ami_data"):
    """Download all four individual headset recordings for a meeting."""
    meeting_dir = os.path.join(output_dir, meeting_id)
    audio_dir = os.path.join(meeting_dir, "audio")
    os.makedirs(audio_dir, exist_ok=True)

    print(f"\nDownloading headset recordings for meeting: {meeting_id}")
    print(f"Output directory: {audio_dir}")
    print("-" * 50)

    downloaded = []
    for headset_num in range(4):
        filename = f"{meeting_id}.Headset-{headset_num}.wav"
        url = f"{AMI_AUDIO_BASE}/{meeting_id}/audio/{filename}"
        dest = os.path.join(audio_dir, filename)
        if download_file(url, dest):
            downloaded.append(dest)

    print(f"\nDownloaded {len(downloaded)}/4 headset recordings")
    return downloaded


def download_headset_mix(meeting_id, output_dir="ami_data"):
    """Download the pre-mixed headset audio for a meeting."""
    audio_dir = os.path.join(output_dir, meeting_id, "audio")
    os.makedirs(audio_dir, exist_ok=True)

    filename = f"{meeting_id}.Mix-Headset.wav"
    url = f"{AMI_AUDIO_BASE}/{meeting_id}/audio/{filename}"
    dest = os.path.join(audio_dir, filename)

    print(f"\nDownloading headset mix for meeting: {meeting_id}")
    download_file(url, dest)
    return dest


def download_annotations(output_dir="ami_data"):
    """Download and unzip the AMI public annotation set."""
    annotations_dir = os.path.join(output_dir, "annotations")
    os.makedirs(annotations_dir, exist_ok=True)

    dest = os.path.join(annotations_dir, "ami_public_manual_1.6.2.zip")

    print(f"\nDownloading AMI annotations...")
    if download_file(AMI_ANNOTATIONS_URL, dest):
        import zipfile
        print("  Extracting annotations...")
        with zipfile.ZipFile(dest, 'r') as z:
            z.extractall(annotations_dir)
        print("  Annotations extracted")

    return annotations_dir


def create_experiment_config(meeting_id, audio_files, output_dir="ami_data"):
    """Write an experiment_config.json describing the four conditions."""
    import json

    config = {
        "meeting_id": meeting_id,
        "audio_files": audio_files,
        "labels": [f"Headset-{i}" for i in range(len(audio_files))],
        "experiments": [
            {"name": "all_honest", "description": "Baseline",
             "tamper_index": None, "tamper_method": None},
            {"name": "tamper_omit", "description": "Headset-3 content omitted",
             "tamper_index": 3, "tamper_method": "omit"},
            {"name": "tamper_alter", "description": "Headset-3 key words altered",
             "tamper_index": 3, "tamper_method": "alter"},
            {"name": "tamper_fabricate", "description": "Headset-3 content fabricated",
             "tamper_index": 3, "tamper_method": "fabricate"},
        ]
    }

    config_path = os.path.join(output_dir, meeting_id, "experiment_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nExperiment config saved to: {config_path}")
    return config_path


def main():
    parser = argparse.ArgumentParser(description="Download AMI Meeting Corpus data")
    parser.add_argument("--meeting", type=str, default="ES2008a",
                        help="Meeting ID")
    parser.add_argument("--output", type=str, default="ami_data",
                        help="Output directory")
    parser.add_argument("--with-annotations", action="store_true",
                        help="Also download the public annotation set")
    parser.add_argument("--with-mix", action="store_true",
                        help="Also download the headset-mix audio")

    args = parser.parse_args()

    print("=" * 60)
    print("AMI Meeting Corpus Downloader")
    print("=" * 60)
    print(f"Meeting: {args.meeting}")
    print(f"Output:  {args.output}")
    print()

    audio_files = download_meeting_headsets(args.meeting, args.output)

    if args.with_mix:
        download_headset_mix(args.meeting, args.output)

    if args.with_annotations:
        download_annotations(args.output)

    if audio_files:
        create_experiment_config(args.meeting, audio_files, args.output)

    print("\n" + "=" * 60)
    print("NEXT STEPS")
    print("=" * 60)
    print(f"""
1. Baseline (all honest):
   python main.py --folder {args.output}/{args.meeting}/audio/

2. Tamper (omit):
   python main.py --folder {args.output}/{args.meeting}/audio/ --tamper 3 --tamper-method omit

3. Tamper (alter):
   python main.py --folder {args.output}/{args.meeting}/audio/ --tamper 3 --tamper-method alter

4. Tamper (fabricate):
   python main.py --folder {args.output}/{args.meeting}/audio/ --tamper 3 --tamper-method fabricate
""")


if __name__ == "__main__":
    main()
