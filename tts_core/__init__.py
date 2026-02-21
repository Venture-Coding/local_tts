"""TTS core package - production-ready TTS pipeline for BFSI applications.

Provides:
- AcousticModel: Multi-speaker Coqui TTS wrapper with MPS support
- VocoderModel, vocode: Modular HiFiGAN vocoder
- Multi-speaker agent registry with embeddings
- Full compliance logging and error handling
"""

from .acoustic_model import AcousticModel
from .vocoder import VocoderModel, vocode
from .multi_speaker import (
    get_speaker_id,
    get_speaker_embedding,
    get_agent_info,
    list_agents,
    register_agent,
    AGENT_SPEAKERS,
    DEFAULT_SPEAKER,
)

__all__ = [
    # Acoustic model
    "AcousticModel",
    # Vocoder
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
]
