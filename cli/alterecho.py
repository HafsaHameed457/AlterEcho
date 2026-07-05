#!/usr/bin/env python3
"""AlterEcho CLI — zero-shot voice cloning from a reference audio clip."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow importing the alterecho package when running the CLI directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from alterecho import __version__
from alterecho.tts_engine import AlterEchoEngine
from alterecho.utils import (
    check_system_deps,
    default_config_path,
    default_model_path,
    default_phonemizer_path,
    parse_blend_args,
    validate_reference_audio,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="alterecho",
        description="Clone a voice from a reference audio clip and synthesize speech.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    parser.add_argument(
        "--reference",
        "-r",
        help="Path to the reference audio file (mono WAV).",
    )
    parser.add_argument(
        "--text",
        "-t",
        help="Text to synthesize in the cloned voice.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="output.wav",
        help="Output WAV file path (default: output.wav).",
    )

    parser.add_argument(
        "--model",
        default=str(default_model_path()),
        help="Path to the VITS-EVO ONNX model.",
    )
    parser.add_argument(
        "--config",
        default=str(default_config_path()),
        help="Path to the VITS-EVO inference config JSON.",
    )
    parser.add_argument(
        "--phonemizer",
        default=str(default_phonemizer_path()),
        help="Path to the DeepPhonemizer checkpoint.",
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "rocm"],
        default="cpu",
        help="Device for the speaker encoder (default: cpu).",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available ONNX Runtime providers and exit.",
    )

    parser.add_argument(
        "--blend",
        nargs="+",
        metavar="AUDIO",
        help="Additional reference audio files to blend with the primary reference.",
    )
    parser.add_argument(
        "--blend-weights",
        nargs="+",
        type=float,
        metavar="WEIGHT",
        help="Weights for blended references (default: 1.0 each).",
    )

    parser.add_argument(
        "--emotion",
        choices=["neutral", "happy", "sad", "angry"],
        default="neutral",
        help="Emotion tag (stub in Phase 1 — currently logs a warning).",
    )

    parser.add_argument(
        "--phonemes",
        action="store_true",
        help="Print generated phonemes to stdout.",
    )

    return parser.parse_args()


def list_devices() -> None:
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime is not installed.", file=sys.stderr)
        sys.exit(1)

    print("Available ONNX Runtime providers:")
    for provider in ort.get_available_providers():
        print(f"  - {provider}")


def main() -> int:
    args = parse_args()

    if args.list_devices:
        list_devices()
        return 0

    if not args.reference or not args.text:
        print(
            "ERROR: --reference and --text are required unless using --list-devices.",
            file=sys.stderr,
        )
        return 2

    # Validate reference audio early.
    reference_path, _, _ = validate_reference_audio(args.reference)

    # Warn about optional system dependencies.
    missing = check_system_deps()
    if missing:
        print(
            f"WARNING: Optional system dependencies not found: {', '.join(missing)}. "
            "Install with: sudo apt-get install espeak-ng ffmpeg libsndfile1-dev",
            file=sys.stderr,
        )

    # Emotion is a stub in Phase 1.
    if args.emotion != "neutral":
        print(
            f"WARNING: Emotion control ('{args.emotion}') is not yet implemented "
            "in Phase 1. Output will be neutral.",
            file=sys.stderr,
        )

    # Parse blending options.
    blend_paths, blend_weights = parse_blend_args(args.blend, args.blend_weights)

    # Resolve output path.
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading AlterEcho engine (device={args.device})...")
    start_load = time.perf_counter()
    engine = AlterEchoEngine(
        model_path=args.model,
        config_path=args.config,
        phonemizer_path=args.phonemizer,
        device=args.device,
    )
    print(f"Engine loaded in {time.perf_counter() - start_load:.2f}s")

    print(f"Synthesizing: {args.text!r}")
    if blend_paths:
        print(f"Voice blending with {len(blend_paths)} extra reference(s)...")
        audio, metadata = engine.clone_blend(
            args.text,
            references=[str(reference_path), *blend_paths],
            weights=[1.0, *(blend_weights or [])],
        )
    else:
        audio, metadata = engine.clone(args.text, reference=reference_path)

    saved_path = engine.save(output_path, audio)

    print(f"Saved audio: {saved_path}")
    print(
        f"Duration: {metadata['audio_duration_seconds']:.2f}s, "
        f"inference: {metadata['inference_seconds']:.2f}s, "
        f"RTF: {metadata['real_time_factor']:.4f}, "
        f"provider: {metadata['provider']}"
    )

    if args.phonemes:
        print(f"Phonemes: {metadata['phonemes']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
