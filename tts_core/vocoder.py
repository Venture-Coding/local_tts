"""VocoderModel — HiFiGAN mel-to-waveform conversion.

NOTE: ``TTS.vocoder.api`` is not present in all Coqui distributions.
This module is imported optionally in ``tts_core/__init__.py`` and will
raise a clear RuntimeError only when you actually instantiate VocoderModel,
not at package import time.
"""

import importlib.util
import logging
from typing import Optional, Union

import numpy as np

from .utils import apply_transformers_shim, resolve_device

# Apply shim before any Coqui import
apply_transformers_shim()

try:
    import torch
except ImportError as exc:
    raise RuntimeError("PyTorch not installed. Run: pip install torch torchaudio") from exc

logger = logging.getLogger(__name__)


class VocoderModel:
    """HiFiGAN vocoder wrapper for mel-to-waveform conversion.

    Loads a Coqui vocoder model and exposes a ``vocode(mel)`` method.
    Only available when ``TTS.vocoder.api`` exists in the installed Coqui package.

    Usage::

        vocoder = VocoderModel()  # loads HiFiGAN
        wav = vocoder.vocode(mel_array)   # mel shape: (80, T)
    """

    def __init__(
        self,
        vocoder_name: str = "vocoder_models/universal/libri-tts/hifigan_v2",
        use_gpu: bool = True,
        device: Optional[str] = None,
    ) -> None:
        """Initialise the vocoder.

        Args:
            vocoder_name: Coqui vocoder model identifier.
            use_gpu:      Whether to attempt GPU acceleration.
            device:       Force a specific device string. Overrides use_gpu.

        Raises:
            RuntimeError: If ``TTS.vocoder.api`` is not available in the
                          installed Coqui package, or if model load fails.
        """
        if importlib.util.find_spec("TTS.vocoder.api") is None:
            raise RuntimeError(
                "TTS.vocoder.api is not available in the installed Coqui package.\n"
                "The standalone vocoder API was removed in newer Coqui distributions.\n"
                "Use AcousticModel.synthesize() for end-to-end synthesis instead."
            )

        from TTS.vocoder.api import Vocoder  # noqa: PLC0415

        self.vocoder_name = vocoder_name
        self.device = resolve_device(preferred=device, use_gpu=use_gpu)

        # Always load on CPU then move; Coqui gpu=True only activates CUDA.
        try:
            self.vocoder = Vocoder(model_name=vocoder_name, progress_bar=False, gpu=False)
        except Exception as exc:
            raise RuntimeError(f"Failed to load vocoder '{vocoder_name}': {exc}") from exc

        if self.device != "cpu":
            try:
                self.vocoder.model.to(self.device)
                logger.info(f"Vocoder moved to {self.device}")
            except Exception as exc:
                logger.warning(f"Could not move vocoder to {self.device}: {exc}. Using CPU.")
                self.device = "cpu"

        logger.info(f"Vocoder ready: {vocoder_name} on {self.device}")

    def vocode(self, mel: np.ndarray) -> np.ndarray:
        """Convert mel-spectrogram to waveform.

        Args:
            mel: Mel-spectrogram array (freq × time), shape (n_mels, T).

        Returns:
            Waveform as float32 numpy array (mono).

        Raises:
            ValueError:   If mel is empty or None.
            RuntimeError: If vocoding fails.
        """
        if mel is None or mel.size == 0:
            raise ValueError("Invalid mel-spectrogram: empty or None")

        try:
            mel_tensor = torch.from_numpy(mel).float().unsqueeze(0).to(self.device)
            with torch.no_grad():
                wav = self.vocoder.decode(mel_tensor)
            wav_np = wav.squeeze().cpu().numpy() if torch.is_tensor(wav) else wav
            logger.debug(f"Vocoded mel {mel.shape} → waveform {wav_np.shape}")
            return np.asarray(wav_np, dtype=np.float32)
        except Exception as exc:
            logger.error(f"Vocoding failed: {exc}")
            raise RuntimeError(f"Vocoding failed: {exc}") from exc


def vocode(mel: np.ndarray, vocoder: Optional[VocoderModel] = None) -> np.ndarray:
    """Convert mel-spectrogram to waveform (functional interface).

    Args:
        mel: Mel-spectrogram array
        vocoder: Optional pre-initialized VocoderModel. If None, creates new instance.

    Returns:
        Waveform (float32, mono)

    Example:
        >>> mel = np.random.randn(80, 100)  # 80 mel-bins, 100 frames
        >>> wav = vocode(mel)
        >>> # or reuse vocoder for multiple calls:
        >>> vocoder = VocoderModel()
        >>> wav = vocode(mel, vocoder)
    """
    if vocoder is None:
        vocoder = VocoderModel()
    return vocoder.vocode(mel)


__all__ = ["VocoderModel", "vocode"]
