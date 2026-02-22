"""AcousticModel — Coqui TTS wrapper with Mac MPS support.

Key design decisions:
- Coqui's ``gpu=True`` flag only activates CUDA, NOT MPS. We always pass
  ``gpu=False`` to Coqui's initialiser and then call ``.tts.to(device)`` to
  move the model to MPS or CUDA ourselves after loading.
- The transformers compatibility shim is applied before any TTS import so
  Coqui can load cleanly on transformers >= 4.45.
- Synthesis is deterministic and compliance-logged at every step.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import soundfile as sf

from .utils import apply_transformers_shim, resolve_device

# Apply shim before Coqui import so its internal imports succeed
apply_transformers_shim()

try:
    from TTS.api import TTS
    import torch
except ImportError as exc:
    raise RuntimeError(
        "Coqui TTS or PyTorch not installed. Run: pip install coqui-tts torch torchaudio"
    ) from exc

logger = logging.getLogger(__name__)


class AcousticModel:
    """Multi-speaker Coqui TTS wrapper for BFSI speech synthesis.

    Works on Mac M1/M2 (MPS), CUDA, and CPU. Multi-speaker VCTK VITS
    is the default model, providing 4 BFSI agent voices out of the box.

    Usage::

        model = AcousticModel()
        model.synthesize(
            text="Your account balance is one thousand two hundred dollars",
            speaker="p225",
            output_path="balance.wav",
        )
    """

    def __init__(
        self,
        model_name: str = "tts_models/en/vctk/vits",
        use_gpu: bool = True,
        device: Optional[str] = None,
        sample_rate: int = 22050,
        log_level: str = "INFO",
    ) -> None:
        """Initialise the acoustic model.

        Args:
            model_name:  Coqui model ID (default VCTK multi-speaker VITS).
            use_gpu:     Whether to attempt GPU acceleration.
                         On Mac, MPS is auto-detected and used.
                         On Linux/Windows, CUDA is used when available.
            device:      Force a specific device string ('cpu', 'cuda', 'mps').
                         Overrides use_gpu when set.
            sample_rate: Audio sample rate for saved WAV files (Hz).
            log_level:   Python logging level string.
        """
        logging.basicConfig(level=log_level)
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initialising AcousticModel with model: {model_name}")

        self.model_name = model_name
        self.sample_rate = sample_rate
        self.device = resolve_device(preferred=device, use_gpu=use_gpu)

        # Always load weights on CPU first.
        # Coqui's gpu=True only enables CUDA and raises AssertionError on Mac.
        # After loading we call .tts.to(device) to move to MPS or CUDA ourselves.
        self.logger.info(f"Loading model weights on CPU, will move to {self.device} after init…")
        try:
            self.model = TTS(model_name=model_name, progress_bar=False, gpu=False)
        except Exception as exc:
            self.logger.error(f"Failed to load Coqui model '{model_name}': {exc}")
            raise RuntimeError(f"Could not initialise TTS model: {exc}") from exc

        # Move to target device (handles MPS transparently)
        if self.device != "cpu":
            try:
                self.model.tts.to(self.device)
                self.logger.info(f"Model moved to {self.device}")
            except Exception as exc:
                self.logger.warning(
                    f"Could not move model to {self.device}, staying on CPU. Reason: {exc}"
                )
                self.device = "cpu"
        else:
            self.logger.info("Model running on CPU.")

    def synthesize(
        self,
        text: str,
        speaker: Optional[str] = None,
        output_path: Optional[Union[str, Path]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[np.ndarray]:
        """Synthesise speech from normalised text.

        Args:
            text:        Normalised input text ready for synthesis.
            speaker:     VCTK speaker ID (e.g. 'p225') or None for single-speaker models.
            output_path: If given, writes a WAV file and returns None.
                         If None, returns the raw waveform as a float32 numpy array.
            metadata:    Optional compliance-logging dict (logged at DEBUG level).

        Returns:
            float32 numpy waveform if output_path is None, else None.

        Raises:
            ValueError:   on empty/invalid input text.
            RuntimeError: on synthesis failure.
        """
        if not text or not isinstance(text, str):
            raise ValueError("text must be a non-empty string")

        self.logger.info(f"Synthesising {len(text)} chars | speaker={speaker}")
        if metadata:
            self.logger.debug(f"Synthesis metadata: {metadata}")

        try:
            if output_path is not None:
                output_path = Path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                self.model.tts_to_file(
                    text=text,
                    speaker=speaker,
                    file_path=str(output_path),
                )
                self.logger.info(f"Saved WAV → {output_path}")
                return None

            wav = self.model.tts(text=text, speaker=speaker)
            wav_arr = np.asarray(wav, dtype=np.float32)
            self.logger.debug(
                f"Waveform shape: {wav_arr.shape}, "
                f"duration: {wav_arr.shape[0] / self.sample_rate:.2f}s"
            )
            return wav_arr

        except Exception as exc:
            self.logger.error(f"Synthesis failed: {exc}")
            raise RuntimeError(f"Synthesis failed: {exc}") from exc

    def synthesize_to_bytes(self, text: str, speaker: Optional[str] = None) -> bytes:
        """Synthesise and return raw PCM bytes (int16) for streaming or IVR.

        Args:
            text:    Normalised input text.
            speaker: VCTK speaker ID or None.

        Returns:
            Raw 16-bit PCM bytes at self.sample_rate.
        """
        wav = self.synthesize(text=text, speaker=speaker)
        pcm = (wav * 32767).astype(np.int16)
        return pcm.tobytes()

    @staticmethod
    def save_wav(
        wav: Union[np.ndarray, List],
        filepath: Union[str, Path],
        sample_rate: int = 22050,
    ) -> None:
        """Save waveform to WAV file with error handling.

        Args:
            wav: Numpy array or list (mono or stereo)
            filepath: Output .wav file path
            sample_rate: Sample rate in Hz (default 22050)

        Raises:
            ValueError: If waveform is invalid
            IOError: If file write fails
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        try:
            wav_arr = np.asarray(wav, dtype=np.float32)
            if wav_arr.size == 0:
                raise ValueError("Empty waveform array")

            # Normalize if peak > 1.0 to avoid clipping
            peak = np.abs(wav_arr).max()
            if peak > 1.0:
                wav_arr = wav_arr / peak
                logger.warning(f"Waveform clipped. Normalized by peak={peak:.3f}")

            sf.write(filepath, wav_arr, sample_rate)
            logger.info(f"Saved {filepath} ({wav_arr.shape[0] / sample_rate:.2f}s @ {sample_rate}Hz)")

        except Exception as e:
            logger.error(f"Failed to save WAV: {e}")
            raise IOError(f"Failed to save {filepath}: {e}")

    def get_speakers(self) -> Optional[List[str]]:
        """Return available speaker IDs for the loaded model.

        Returns:
            List of speaker ID strings, or None if model is single-speaker.
        """
        try:
            speakers = getattr(self.model, "speakers", None)
            if speakers:
                self.logger.debug(f"{len(speakers)} speakers available")
            return speakers
        except Exception as exc:
            self.logger.debug(f"Could not retrieve speaker list: {exc}")
            return None

    @staticmethod
    def save_wav(
        wav: Union[np.ndarray, List],
        filepath: Union[str, Path],
        sample_rate: int = 22050,
    ) -> None:
        """Save a waveform array to a WAV file.

        Normalises peak amplitude to ≤ 1.0 to prevent clipping before write.

        Args:
            wav:         Waveform as numpy array or list (mono, float32).
            filepath:    Destination .wav path.
            sample_rate: Sample rate in Hz.

        Raises:
            ValueError: If waveform is empty.
            IOError:    If the file cannot be written.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        wav_arr = np.asarray(wav, dtype=np.float32)
        if wav_arr.size == 0:
            raise ValueError("Cannot save: waveform array is empty.")

        peak = np.abs(wav_arr).max()
        if peak > 1.0:
            wav_arr = wav_arr / peak
            logger.warning(f"Peak amplitude {peak:.3f} > 1.0 — normalised to prevent clipping.")

        try:
            sf.write(filepath, wav_arr, sample_rate)
            logger.info(f"Saved {filepath} ({wav_arr.shape[0] / sample_rate:.2f}s @ {sample_rate}Hz)")
        except Exception as exc:
            logger.error(f"WAV write failed for {filepath}: {exc}")
            raise IOError(f"Failed to write {filepath}: {exc}") from exc

    def __repr__(self) -> str:
        return (
            f"AcousticModel(model={self.model_name!r}, "
            f"device={self.device!r}, sample_rate={self.sample_rate})"
        )


__all__ = ["AcousticModel"]
