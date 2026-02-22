"""Shared utilities for the tts_core package.

Provides:
- Device resolution (MPS / CUDA / CPU) used by both AcousticModel and VocoderModel
- Transformers compatibility shim for Coqui TTS
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def apply_transformers_shim() -> None:
    """Patch transformers.pytorch_utils for Coqui compatibility.

    Coqui TTS imports `isin_mps_friendly` from transformers.pytorch_utils.
    transformers >= 4.45 removed this symbol. We restore it using torch.isin,
    which has had Mac MPS support since PyTorch 2.0.
    """
    try:
        import transformers.pytorch_utils as _pu
        if not hasattr(_pu, "isin_mps_friendly"):
            import torch

            def _isin_mps_friendly(elements, test_elements):
                return torch.isin(elements, test_elements)

            _pu.isin_mps_friendly = _isin_mps_friendly
            logger.debug("Applied isin_mps_friendly shim for Coqui/transformers compatibility.")
    except Exception:
        # Non-fatal: shim is only needed in specific version combos.
        pass


def resolve_device(preferred: Optional[str] = None, use_gpu: bool = True) -> str:
    """Resolve the best available compute device.

    Priority order:
      1. `preferred` if explicitly given
      2. Apple MPS if available and use_gpu=True
      3. CUDA if available and use_gpu=True
      4. CPU fallback

    NOTE: Coqui's `gpu=True` flag in older versions only enables CUDA,
    not MPS. Device placement is handled separately via model.to(device).

    Args:
        preferred: Force a specific device string ('cpu', 'cuda', 'mps').
        use_gpu:   Whether GPU acceleration is desired.

    Returns:
        Device string, e.g. 'mps', 'cuda', or 'cpu'.
    """
    import torch

    if preferred:
        logger.info(f"Using explicitly requested device: {preferred}")
        return preferred

    if not use_gpu:
        logger.info("GPU disabled by caller. Using CPU.")
        return "cpu"

    if torch.backends.mps.is_available():
        logger.info("Apple MPS detected — using Metal GPU acceleration.")
        return "mps"

    if torch.cuda.is_available():
        logger.info(f"CUDA GPU detected: {torch.cuda.get_device_name(0)}")
        return "cuda"

    logger.warning("No GPU detected. Falling back to CPU.")
    return "cpu"
