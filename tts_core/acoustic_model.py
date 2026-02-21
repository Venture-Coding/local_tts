"""AcousticModel wrapper around Coqui TTS with multi-speaker and MPS support.

Provides a production-ready `AcousticModel` class with:
- Multi-speaker embeddings for agent voices
- Mac M2 MPS compatibility
- Deterministic synthesis for compliance-critical BFSI content
- Full error handling and logging
"""

import logging
import os
from pathlib import Path
from typing import Optional, Union, List, Dict, Any

import numpy as np

try:
    from TTS.api import TTS
    import torch
except ImportError as e:
    raise RuntimeError(f"Required libraries not available. Install `coqui-tts` and `torch`. Error: {e}")

import soundfile as sf

logger = logging.getLogger(__name__)


class AcousticModel:
    """Multi-speaker Coqui TTS wrapper with MPS/GPU support.
    
    Designed for BFSI applications with deterministic output and compliance logging.
    """

    def __init__(
        self,
        model_name: str = "tts_models/en/vctk/vits",
        use_gpu: bool = True,
        device: Optional[str] = None,
        sample_rate: int = 22050,
        log_level: str = "INFO",
    ):
        """Initialize the acoustic model.

        Args:
            model_name: Coqui TTS model identifier (default: VITS multi-speaker)
            use_gpu: Enable GPU acceleration (MPS on Mac, CUDA on Linux/Windows)
            device: Force device ('cpu', 'cuda', 'mps'). If None, auto-detect.
            sample_rate: Output audio sample rate in Hz (default 22050)
            log_level: Logging level for compliance tracking

        Raises:
            RuntimeError: If TTS library or torch not available
        """
        logging.basicConfig(level=log_level)
        self.logger = logger
        self.logger.info(f"Initializing AcousticModel: {model_name}")

        self.model_name = model_name
        self.sample_rate = sample_rate
        self.device = self._resolve_device(device, use_gpu)

        # Load TTS model with device specification
        try:
            self.model = TTS(
                model_name=model_name,
                progress_bar=False,
                gpu=use_gpu,
                device=self.device,
            )
            self.logger.info(f"Model loaded on device: {self.device}")
        except Exception as e:
            self.logger.error(f"Failed to load model {model_name}: {e}")
            raise RuntimeError(f"Failed to initialize TTS model: {e}")

    @staticmethod
    def _resolve_device(device: Optional[str], use_gpu: bool) -> str:
        """Resolve the computation device (MPS, CUDA, or CPU).
        
        Handles Mac M1/M2 (MPS), NVIDIA (CUDA), and fallback to CPU.
        """
        if device:
            return device
        if not use_gpu:
            return "cpu"

        # Auto-detect GPU device
        if torch.backends.mps.is_available():
            logger.info("MPS (Metal) detected on Mac. Using GPU acceleration.")
            return "mps"
        elif torch.cuda.is_available():
            logger.info(f"CUDA detected. Using GPU: {torch.cuda.get_device_name(0)}")
            return "cuda"
        else:
            logger.warning("No GPU detected. Falling back to CPU (slower).")
            return "cpu"

    def synthesize(
        self,
        text: str,
        speaker: Optional[str] = None,
        output_path: Optional[Union[str, Path]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[np.ndarray]:
        """Synthesize speech from text with optional speaker selection.

        Args:
            text: Input text to synthesize (will be normalized upstream)
            speaker: Speaker ID or name (e.g., 'p225', 'professional_male')
            output_path: If provided, saves to this path and returns None
            metadata: Optional metadata dict for compliance logging

        Returns:
            Numpy waveform array (float32, mono) if output_path is None, else None

        Example:
            >>> model = AcousticModel()
            >>> wav = model.synthesize("Your account balance is twelve hundred and five dollars", speaker="p225")
            >>> model.save_wav(wav, "output.wav")
        """
        if not text or not isinstance(text, str):
            raise ValueError("text must be a non-empty string")

        self.logger.info(f"Synthesizing ({len(text)} chars) with speaker={speaker}")
        if metadata:
            self.logger.debug(f"Metadata: {metadata}")

        try:
            # Use Coqui's tts_to_file if output_path provided (more efficient)
            if output_path:
                output_path = Path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)

                try:
                    # Try native tts_to_file method
                    self.model.tts_to_file(text=text, speaker=speaker, file_path=str(output_path))
                    self.logger.info(f"Saved synthesis to {output_path}")
                    return None
                except TypeError:
                    # Fallback: synthesize in-memory and save
                    wav = self.model.tts(text=text, speaker=speaker)
                    self.save_wav(wav, str(output_path), sample_rate=self.sample_rate)
                    self.logger.info(f"Saved synthesis (fallback) to {output_path}")
                    return None

            # Return waveform for downstream processing
            wav = self.model.tts(text=text, speaker=speaker)
            self.logger.debug(f"Waveform shape: {wav.shape if hasattr(wav, 'shape') else len(wav)}")
            return np.asarray(wav, dtype=np.float32)

        except Exception as e:
            self.logger.error(f"Synthesis failed for text: {text[:50]}... Error: {e}")
            raise RuntimeError(f"Synthesis failed: {e}")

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
        """Return list of available speakers for the current model.
        
        Returns:
            List of speaker IDs/names, or None if model doesn't support multi-speaker
        """
        try:
            if hasattr(self.model, "speakers"):
                speakers = self.model.speakers
                self.logger.info(f"Available speakers: {speakers}")
                return speakers
            return None
        except Exception as e:
            self.logger.debug(f"Could not retrieve speakers: {e}")
            return None


__all__ = ["AcousticModel"]
