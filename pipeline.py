"""
pipeline.py

Audio -> transcript -> summary pipeline for a single recording.
Uses Whisper (ASR), pyannote (diarisation), and a local LLM via Ollama
(summarisation). Models are loaded once and cached at module scope.

Device selection: MPS if available, then CUDA, then CPU. Falls back to
CPU on per-component error.
"""

import os
import whisper
import ollama
import tempfile
import torch
import librosa
from pydub import AudioSegment
from pyannote.audio import Pipeline


def _get_device():
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

DEVICE = _get_device()
print(f"[pipeline] Using device: {DEVICE}", flush=True)


_whisper_model = None
_diarization_pipeline = None


def load_models(whisper_size="base"):
    """Load Whisper and pyannote once. Returns (whisper_model, diarization_pipeline)."""
    global _whisper_model, _diarization_pipeline

    if _whisper_model is None:
        print(f"Loading Whisper model ({whisper_size}) on {DEVICE}...", flush=True)
        try:
            _whisper_model = whisper.load_model(whisper_size, device=str(DEVICE))
        except (RuntimeError, NotImplementedError) as e:
            print(f"[pipeline] Whisper failed on {DEVICE} ({e}); using CPU.", flush=True)
            _whisper_model = whisper.load_model(whisper_size, device="cpu")

    if _diarization_pipeline is None:
        print("Loading pyannote diarization pipeline...", flush=True)
        _diarization_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
        )
        try:
            _diarization_pipeline.to(DEVICE)
            print(f"[pipeline] pyannote moved to {DEVICE}", flush=True)
        except (RuntimeError, NotImplementedError, AttributeError, TypeError) as e:
            print(f"[pipeline] pyannote .to({DEVICE}) failed ({e}); using CPU.", flush=True)

    return _whisper_model, _diarization_pipeline


def run_diarization(audio_path):
    """Run speaker diarization. Returns list of (start_ms, end_ms, speaker)."""
    _, pipeline = load_models()

    waveform, sample_rate = librosa.load(audio_path, sr=None, mono=True)
    waveform = torch.tensor(waveform).unsqueeze(0)

    diarization = pipeline({
        "waveform": waveform,
        "sample_rate": sample_rate
    })

    if hasattr(diarization, "speaker_diarization"):
        diarization = diarization.speaker_diarization
    elif hasattr(diarization, "annotation"):
        diarization = diarization.annotation

    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        start_ms = int(turn.start * 1000)
        end_ms = int(turn.end * 1000)
        if end_ms > start_ms:
            segments.append((start_ms, end_ms, speaker))

    return segments


def merge_short_segments(segments, gap_threshold_ms=1000):
    """Merge same-speaker segments separated by less than gap_threshold_ms."""
    if not segments:
        return segments

    merged = [segments[0]]
    for start, end, speaker in segments[1:]:
        prev_start, prev_end, prev_speaker = merged[-1]
        if speaker == prev_speaker and (start - prev_end) < gap_threshold_ms:
            merged[-1] = (prev_start, end, speaker)
        else:
            merged.append((start, end, speaker))
    return merged


def filter_short_segments(segments, min_duration_ms=300):
    """Drop segments shorter than min_duration_ms."""
    return [(s, e, spk) for s, e, spk in segments if (e - s) >= min_duration_ms]


def transcribe_segments(audio_path, segments):
    """Transcribe each segment. Returns list of (speaker, text)."""
    whisper_model, _ = load_models()
    audio = AudioSegment.from_file(audio_path)

    use_fp16 = (DEVICE.type == "cuda")

    speaker_lines = []
    for start_ms, end_ms, speaker in segments:
        chunk = audio[start_ms:end_ms]
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            temp_path = tmp.name
            chunk.export(temp_path, format="wav")
        try:
            result = whisper_model.transcribe(temp_path, fp16=use_fp16)
            text = result["text"].strip()
            if text:
                speaker_lines.append((speaker, text))
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    return speaker_lines


def format_transcript(speaker_lines):
    return "\n".join(f"{spk}: {text}" for spk, text in speaker_lines)


def summarise(transcript, model_name="qwen2.5-coder:3b"):
    """Generate a meeting summary using the local LLM."""
    if not transcript.strip():
        return ""

    response = ollama.chat(
        model=model_name,
        messages=[{
            "role": "user",
            "content": (
                "You are a meeting summarisation assistant. "
                "Summarise the following speaker-labelled meeting transcript. "
                "Include: key topics discussed, decisions made, and action items. "
                "Be concise but thorough.\n\n"
                f"Transcript:\n{transcript}"
            )
        }]
    )
    return response["message"]["content"].strip()


def process_recording(audio_path, whisper_size="base", llm_model="qwen2.5-coder:3b"):
    """End-to-end processing of one audio file. Returns dict with transcript and summary."""
    print(f"\nProcessing: {os.path.basename(audio_path)}")
    print("=" * 60)

    print("Step 1: Speaker diarization...")
    raw_segments = run_diarization(audio_path)
    print(f"  Found {len(raw_segments)} raw segments")

    merged = merge_short_segments(raw_segments)
    filtered = filter_short_segments(merged)
    print(f"  After merging/filtering: {len(filtered)} segments")

    print("Step 2: Transcription...")
    speaker_lines = transcribe_segments(audio_path, filtered)
    transcript = format_transcript(speaker_lines)
    print(f"  Transcribed {len(speaker_lines)} utterances")

    print("Step 3: Summarisation...")
    summary = summarise(transcript, llm_model)
    print(f"  Generated summary ({len(summary)} chars)")

    return {
        "audio_path": audio_path,
        "transcript": transcript,
        "summary": summary,
        "num_segments": len(filtered),
        "num_utterances": len(speaker_lines),
    }
