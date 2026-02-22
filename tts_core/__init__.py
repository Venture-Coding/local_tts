"""TTS core package - production-ready TTS pipeline for BFSI applications.

Provides:
- AcousticModel: Multi-speaker Coqui TTS wrapper with MPS support
- VocoderModel, vocode: Modular HiFiGAN vocoder
- Multi-speaker agent registry with embeddings
- Full compliance logging and error handling
"""

import logging

from .utils import apply_transformers_shim, resolve_device
from .acoustic_model import AcousticModel
from .multi_speaker import (
    get_speaker_id,
    get_speaker_embedding,
    get_agent_info,
    list_agents,
    register_agent,
    AGENT_SPEAKERS,
    DEFAULT_SPEAKER,
)

logger = logging.getLogger(__name__)

# Optional vocoder export: some Coqui distributions do not provide TTS.vocoder.api
try:
    from .vocoder import VocoderModel, vocode
except Exception as e:
    VocoderModel = None
    vocode = None
    logger.warning(f"Vocoder module unavailable; continuing without vocoder exports. Error: {e}")

__all__ = [
    # Acoustic model
    "AcousticModel",
    # Vocoder (optional)
    "VocoderModel",
    "vocode",
    # Multi-speaker
    "get_speaker_id",
    "get_speaker_embedding",
    "get_agent_info",
    "list_agents",
    "register_agent",
    "AGENT_SPEAKERS",
    "DEFAULT_SPEAKER",
    # Shared utils
    "apply_transformers_shim",
    "resolve_device",
]
