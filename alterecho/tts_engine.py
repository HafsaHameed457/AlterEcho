"""AlterEcho TTS engine wrapper around VITS-EVO."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np

from alterecho.utils import (
    default_config_path,
    default_model_path,
    default_phonemizer_path,
    ensure_vendor_in_path,
    resolve_path,
)

# Make vendor/vits-evo importable before importing upstream modules.
ensure_vendor_in_path()

from onnx_tts import VitsEvo  # noqa: E402
from resemblyzer_onnx import OnnxVoiceEncoder  # noqa: E402


class AlterEchoEngine:
    """Zero-shot voice cloning TTS engine."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        config_path: str | Path | None = None,
        phonemizer_path: str | Path | None = None,
        device: str = "cpu",
    ):
        model_path = resolve_path(model_path, default_model_path())
        config_path = resolve_path(config_path, default_config_path())
        phonemizer_path = resolve_path(phonemizer_path, default_phonemizer_path())

        for label, path in [
            ("TTS model", model_path),
            ("inference config", config_path),
            ("phonemizer checkpoint", phonemizer_path),
        ]:
            if not path.exists():
                raise FileNotFoundError(
                    f"{label} not found: {path}. Run ./setup_model.sh to download it."
                )

        self.device = device
        self.model_path = model_path
        self.config_path = config_path
        self.phonemizer_path = phonemizer_path

        self.tts = VitsEvo(
            str(model_path),
            config_path=str(config_path),
            phonemizer_checkpoint=str(phonemizer_path),
        )
        self.encoder = OnnxVoiceEncoder(device=device)

    @property
    def sampling_rate(self) -> int:
        return self.tts.sampling_rate

    def clone(
        self,
        text: str,
        reference: str | Path,
    ) -> tuple[np.ndarray, dict]:
        """Synthesize speech cloning a single reference voice.

        Returns:
            (audio_array, metadata_dict)
        """
        start = time.perf_counter()
        embedding = self.encoder.make_embedding(str(reference))
        audio, phonemes = self.tts.synthesize(
            text.strip(),
            speaker_embedding=embedding,
            return_phonemes=True,
        )
        elapsed = time.perf_counter() - start
        metadata = self._build_metadata(audio, elapsed, phonemes)
        return audio, metadata

    def clone_blend(
        self,
        text: str,
        references: Sequence[str | Path],
        weights: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Synthesize speech blending multiple reference voices."""
        start = time.perf_counter()
        sources = [str(r) for r in references]
        embedding = self.encoder.make_embedding(sources, factors=weights)
        audio, phonemes = self.tts.synthesize(
            text.strip(),
            speaker_embedding=embedding,
            return_phonemes=True,
        )
        elapsed = time.perf_counter() - start
        metadata = self._build_metadata(audio, elapsed, phonemes)
        return audio, metadata

    def save(self, path: str | Path, audio: np.ndarray) -> Path:
        """Save audio array to a WAV file at the engine sampling rate."""
        return Path(self.tts.save_wav(str(path), audio))

    def _build_metadata(
        self,
        audio: np.ndarray,
        elapsed: float,
        phonemes: str,
    ) -> dict:
        audio_seconds = float(len(audio)) / float(self.sampling_rate)
        rtf = elapsed / max(audio_seconds, 1e-8)
        provider = self.tts.providers[0] if self.tts.providers else "unknown"
        return {
            "audio_duration_seconds": audio_seconds,
            "inference_seconds": elapsed,
            "real_time_factor": rtf,
            "provider": provider,
            "sampling_rate": self.sampling_rate,
            "phonemes": phonemes,
        }
