"""Modular vocoder for mel-spectrogram to waveform conversion.

Provides HiFiGAN vocoding with a swappable API. Can be extended to support
other vocoders (MB-MelGAN, UnivNet) without changing the main TTS pipeline.
"""

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np

try:
    from TTS.vocoder.api import Vocoder
    import torch
except ImportError as e:
    raise RuntimeError(f"Required libraries not available. Install `coqui-tts` and `torch`. Error: {e}")

logger = logging.getLogger(__name__)


class VocoderModel:
    """HiFiGAN vocoder wrapper for mel-to-waveform conversion.
    
    Designed for modular integration; allows easy swapping of vocoder models
    without changing the TTS pipeline.
    """

    def __init__(
        self,
        vocoder_name: str = "vocoder_models/universal/libri-tts/hifigan_v2",
        use_gpu: bool = True,
        device: Optional[str] = None,
    ):
        """Initialize the vocoder model.

        Args:
            vocoder_name: Coqui vocoder model identifier
            use_gpu: Enable GPU acceleration
            device: Force device ('cpu', 'cuda', 'mps'). If None, auto-detect.

        Raises:
            RuntimeError: If vocoder library not available
        """
        self.vocoder_name = vocoder_name
        self.device = self._resolve_device(device, use_gpu)

        try:
            self.vocoder = Vocoder(
                model_name=vocoder_name,
                progress_bar=False,
                gpu=use_gpu,
                device=self.device,
            )
            logger.info(f"Vocoder loaded: {vocoder_name} on device {self.device}")
        except Exception as e:
            logger.error(f"Failed to load vocoder {vocoder_name}: {e}")
            raise RuntimeError(f"Failed to initialize vocoder: {e}")

    @staticmethod
    def _resolve_device(device: Optional[str], use_gpu: bool) -> str:
        """Resolve computation device (MPS, CUDA, or CPU)."""
        if device:
            return device
        if not use_gpu:
            return "cpu"
        if torch.backends.mps.is_available():
            logger.info("Using MPS (Metal) GPU on Mac")
            return "mps"
        elif torch.cuda.is_available():
            logger.info(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
            return "cuda"
        else:
            logger.warning("No GPU available. Using CPU (slower).")
            return "cpu"

    def vocode(self, mel: np.ndarray) -> np.ndarray:
        """Convert mel-spectrogram to waveform.

        Args:
            mel: Mel-spectrogram array (freq × time, typically 80 × T)

        Returns:
            Waveform array (mono, float32)

        Raises:
            ValueError: If mel-spectrogram is invalid
        """
        if mel is None or mel.size == 0:
            raise ValueError("Invalid mel-spectrogram: empty or None")

        try:
            mel_tensor = torch.from_numpy(mel).float().unsqueeze(0)
            if self.device == "mps":
                mel_tensor = mel_tensor.to(self.device)
            else:
                mel_tensor = mel_tensor.to(self.device)

            with torch.no_grad():
                wav = self.vocoder.decode(mel_tensor)

            # Convert to numpy
            wav = wav.squeeze().cpu().numpy() if torch.is_tensor(wav) else wav
            logger.debug(f"Vocoded mel {mel.shape} -> waveform {wav.shape}")
            return np.asarray(wav, dtype=np.float32)

        except Exception as e:
            logger.error(f"Vocoding failed: {e}")
            raise RuntimeError(f"Vocoding failed: {e}")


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
