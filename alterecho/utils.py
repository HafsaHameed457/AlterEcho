"""Utility helpers for AlterEcho."""

from __future__ import annotations

import os
import sys
import wave
from pathlib import Path
from typing import Sequence


def project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).resolve().parent.parent


def vendor_path() -> Path:
    """Return the vendor directory containing upstream code."""
    return project_root() / "vendor" / "vits-evo"


def models_path() -> Path:
    """Return the models directory."""
    return project_root() / "models"


def default_model_path() -> Path:
    """Return the default VITS-EVO ONNX model path."""
    return models_path() / "vits-evo-zero-shot-v1.onnx"


def default_config_path() -> Path:
    """Return the default inference config path."""
    return vendor_path() / "configs" / "zero_shot_pretrain_nosdp_1gpu.inference.json"


def default_phonemizer_path() -> Path:
    """Return the default DeepPhonemizer checkpoint path."""
    return models_path() / "en_us_cmudict_ipa_forward.pt"


def ensure_vendor_in_path() -> None:
    """Insert vendor/vits-evo into sys.path so its modules can be imported."""
    vpath = str(vendor_path())
    if vpath not in sys.path:
        sys.path.insert(0, vpath)


def validate_reference_audio(path: str | Path) -> tuple[Path, int, int]:
    """Validate that a reference audio file exists and is a readable WAV.

    Returns:
        Tuple of (absolute_path, num_channels, sample_rate).

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file is not a mono WAV or cannot be read.
    """
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Reference audio not found: {path}")
    if not path.is_file():
        raise ValueError(f"Reference audio path is not a file: {path}")

    try:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            frames = wf.getnframes()
    except wave.Error as exc:
        raise ValueError(f"Cannot read reference audio as WAV: {path}") from exc

    if channels != 1:
        raise ValueError(f"Reference audio must be mono, got {channels} channels.")
    if frames == 0:
        raise ValueError("Reference audio contains no frames.")

    duration = frames / sample_rate
    if duration < 1.0:
        raise ValueError(
            f"Reference audio is too short ({duration:.2f}s). Use at least 1 second."
        )

    return path, channels, sample_rate


def parse_blend_args(
    blend_paths: Sequence[str] | None,
    blend_weights: Sequence[float] | None,
) -> tuple[list[str] | None, list[float] | None]:
    """Validate and normalize voice-blending arguments.

    Returns:
        (blend_paths, blend_weights) where weights default to 1.0 each if paths
        are provided but weights are not.
    """
    if not blend_paths:
        return None, None

    paths = [str(p) for p in blend_paths]
    if blend_weights is None:
        weights = [1.0] * len(paths)
    else:
        weights = [float(w) for w in blend_weights]
        if len(weights) != len(paths):
            raise ValueError(
                f"Number of blend weights ({len(weights)}) must match number of "
                f"blend references ({len(paths)})."
            )
        if any(w < 0 for w in weights):
            raise ValueError("Blend weights must be non-negative.")
        if sum(weights) <= 0:
            raise ValueError("Blend weights must sum to a positive value.")

    return paths, weights


def resolve_path(path: str | Path | None, default: Path) -> Path:
    """Resolve a user-supplied path or return the default."""
    if path is None:
        return default
    return Path(path).expanduser().resolve()


def check_system_deps() -> list[str]:
    """Check for optional system dependencies and return missing ones."""
    missing = []
    for binary in ("espeak-ng", "ffmpeg"):
        if not any(
            os.access(os.path.join(p, binary), os.X_OK)
            for p in os.environ.get("PATH", "").split(os.pathsep)
            if p
        ):
            missing.append(binary)
    return missing
