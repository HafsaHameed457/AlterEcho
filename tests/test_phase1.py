"""Phase 1 tests for AlterEcho CLI and engine."""

from __future__ import annotations

import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from alterecho import __version__
from alterecho.tts_engine import AlterEchoEngine
from alterecho.utils import (
    default_model_path,
    default_phonemizer_path,
    parse_blend_args,
    validate_reference_audio,
)


def make_sine_wav(path: Path, duration: float = 5.0, sample_rate: int = 22050) -> Path:
    """Create a simple mono sine-wave WAV for testing."""
    t = np.linspace(0.0, duration, int(sample_rate * duration), endpoint=False)
    audio = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    sf.write(str(path), audio, sample_rate)
    return path


def test_version():
    assert __version__ == "0.1.0"


def test_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "cli.alterecho", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--reference" in result.stdout
    assert "--text" in result.stdout
    assert "--output" in result.stdout


def test_cli_list_devices():
    result = subprocess.run(
        [sys.executable, "-m", "cli.alterecho", "--list-devices"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "Available ONNX Runtime providers" in result.stdout


def test_validate_reference_audio(tmp_path: Path):
    audio_path = tmp_path / "test.wav"
    make_sine_wav(audio_path, duration=2.0)

    path, channels, sample_rate = validate_reference_audio(audio_path)
    assert path == audio_path.resolve()
    assert channels == 1
    assert sample_rate == 22050


def test_validate_reference_audio_too_short(tmp_path: Path):
    audio_path = tmp_path / "short.wav"
    make_sine_wav(audio_path, duration=0.5)

    with pytest.raises(ValueError, match="too short"):
        validate_reference_audio(audio_path)


def test_parse_blend_args():
    paths, weights = parse_blend_args(["a.wav", "b.wav"], [1.0, 0.5])
    assert paths == ["a.wav", "b.wav"]
    assert weights == [1.0, 0.5]

    paths, weights = parse_blend_args(["a.wav", "b.wav"], None)
    assert paths == ["a.wav", "b.wav"]
    assert weights == [1.0, 1.0]

    paths, weights = parse_blend_args(None, None)
    assert paths is None
    assert weights is None

    with pytest.raises(ValueError, match="must match"):
        parse_blend_args(["a.wav", "b.wav"], [1.0])

    with pytest.raises(ValueError, match="non-negative"):
        parse_blend_args(["a.wav"], [-1.0])


def test_engine_loads_if_models_present():
    """Test that the engine can be instantiated when models are downloaded."""
    if not default_model_path().exists() or not default_phonemizer_path().exists():
        pytest.skip("Models not downloaded; run ./setup_model.sh")

    engine = AlterEchoEngine(device="cpu")
    assert engine.sampling_rate == 48000
    assert engine.device == "cpu"


def test_engine_synthesizes_if_models_present(tmp_path: Path):
    """End-to-end test: synthesize audio from a synthetic reference."""
    if not default_model_path().exists() or not default_phonemizer_path().exists():
        pytest.skip("Models not downloaded; run ./setup_model.sh")

    reference = tmp_path / "ref.wav"
    make_sine_wav(reference, duration=5.0, sample_rate=22050)

    engine = AlterEchoEngine(device="cpu")
    audio, metadata = engine.clone("Hello, this is a test.", reference)

    assert isinstance(audio, np.ndarray)
    assert audio.ndim == 1
    assert len(audio) > 0
    assert metadata["audio_duration_seconds"] > 0
    assert metadata["real_time_factor"] > 0

    output = tmp_path / "out.wav"
    saved = engine.save(output, audio)
    assert saved.exists()
    assert saved.stat().st_size > 0


def test_cli_synthesizes_if_models_present(tmp_path: Path):
    """End-to-end CLI test."""
    if not default_model_path().exists() or not default_phonemizer_path().exists():
        pytest.skip("Models not downloaded; run ./setup_model.sh")

    reference = tmp_path / "ref.wav"
    output = tmp_path / "out.wav"
    make_sine_wav(reference, duration=5.0)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "cli.alterecho",
            "--reference",
            str(reference),
            "--text",
            "Hello from AlterEcho.",
            "--output",
            str(output),
            "--device",
            "cpu",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert output.exists()
    assert output.stat().st_size > 0
