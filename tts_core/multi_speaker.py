"""Multi-speaker agent identity mapping and speaker embedding management.

Maps agent personas (professional_male, friendly_female, neutral_male) to speaker IDs
and provides speaker embedding vectors for fine-tuning and synthesis control.

Designed for BFSI domain with compliance logging support.
"""

import logging
from typing import Dict, Optional, List, Union
import numpy as np

logger = logging.getLogger(__name__)

# BFSI Agent Personas mapped to Coqui VITS speaker IDs (VCTK dataset)
# These are speaker indices from VCTK dataset used in Coqui's pretrained VITS model
AGENT_SPEAKERS: Dict[str, Dict[str, Union[str, List[float]]]] = {
    "professional_male": {
        "speaker_id": "p225",
        "agent_name": "Professional Banking Officer",
        "description": "Formal, authoritative, suitable for account updates and compliance notices",
        "embedding": [0.8, 0.2, 0.1, 0.3, 0.5],  # Placeholder speaker embedding
    },
    "friendly_female": {
        "speaker_id": "p226",
        "agent_name": "Friendly Customer Service",
        "description": "Warm, approachable, suitable for general inquiries and support",
        "embedding": [0.3, 0.7, 0.4, 0.6, 0.2],
    },
    "neutral_male": {
        "speaker_id": "p227",
        "agent_name": "Neutral System Voice",
        "description": "Clear, neutral, suitable for standard announcements",
        "embedding": [0.5, 0.5, 0.5, 0.5, 0.5],
    },
    "professional_female": {
        "speaker_id": "p228",
        "agent_name": "Professional Financial Advisor",
        "description": "Confident, knowledgeable, suitable for investment and advisory content",
        "embedding": [0.6, 0.4, 0.3, 0.7, 0.4],
    },
}

# Default speaker fallback
DEFAULT_SPEAKER = "neutral_male"


def get_speaker_id(agent_name: str, fallback: Optional[str] = None) -> str:
    """Get speaker ID from agent name with fallback.

    Args:
        agent_name: Agent persona name (e.g., 'professional_male')
        fallback: Fallback agent if agent_name not found (default: DEFAULT_SPEAKER)

    Returns:
        Speaker ID string (e.g., 'p225')

    Raises:
        ValueError: If agent not found and no fallback available
    """
    if agent_name in AGENT_SPEAKERS:
        speaker_id = AGENT_SPEAKERS[agent_name]["speaker_id"]
        logger.debug(f"Resolved agent '{agent_name}' -> speaker '{speaker_id}'")
        return speaker_id

    fallback = fallback or DEFAULT_SPEAKER
    if fallback in AGENT_SPEAKERS:
        speaker_id = AGENT_SPEAKERS[fallback]["speaker_id"]
        logger.warning(f"Agent '{agent_name}' not found. Using fallback '{fallback}' -> '{speaker_id}'")
        return speaker_id

    raise ValueError(f"Agent '{agent_name}' not found and no fallback available.")


def get_speaker_embedding(agent_name: str, fallback: Optional[str] = None) -> np.ndarray:
    """Get speaker embedding vector for an agent.

    Used for fine-tuning or as input to speaker-aware models.

    Args:
        agent_name: Agent persona name
        fallback: Fallback agent if not found

    Returns:
        Numpy array of speaker embedding

    Raises:
        ValueError: If agent not found and no fallback
    """
    if agent_name in AGENT_SPEAKERS:
        emb = AGENT_SPEAKERS[agent_name]["embedding"]
        logger.debug(f"Retrieved embedding for agent '{agent_name}'")
        return np.array(emb, dtype=np.float32)

    fallback = fallback or DEFAULT_SPEAKER
    if fallback in AGENT_SPEAKERS:
        emb = AGENT_SPEAKERS[fallback]["embedding"]
        logger.warning(f"Agent '{agent_name}' not found. Using embedding for fallback '{fallback}'")
        return np.array(emb, dtype=np.float32)

    raise ValueError(f"Agent '{agent_name}' not found and no fallback available.")


def get_agent_info(agent_name: str) -> Dict:
    """Get full metadata for an agent.

    Args:
        agent_name: Agent persona name

    Returns:
        Dictionary with speaker_id, agent_name, description, embedding

    Raises:
        ValueError: If agent not found
    """
    if agent_name not in AGENT_SPEAKERS:
        raise ValueError(f"Agent '{agent_name}' not found. Available agents: {list_agents()}")

    info = AGENT_SPEAKERS[agent_name].copy()
    info["embedding"] = np.array(info["embedding"], dtype=np.float32)
    logger.info(f"Agent info: {agent_name} -> {info['agent_name']}")
    return info


def list_agents() -> List[str]:
    """Return list of available agent personas.

    Returns:
        List of agent names (keys)
    """
    agents = list(AGENT_SPEAKERS.keys())
    logger.debug(f"Available agents: {agents}")
    return agents


def register_agent(
    name: str,
    speaker_id: str,
    agent_name: str,
    description: str,
    embedding: Optional[List[float]] = None,
) -> None:
    """Register a new agent persona (extensible for future voices).

    Args:
        name: Unique identifier (e.g., 'custom_voice')
        speaker_id: Coqui TTS speaker ID (e.g., 'p229')
        agent_name: Human-readable agent name
        description: Description for compliance logging
        embedding: Optional speaker embedding vector

    Example:
        >>> register_agent(
        ...     "australian_specialist",
        ...     "p230",
        ...     "Australian Banking Specialist",
        ...     "Local Australian accent",
        ...     embedding=[0.7, 0.3, 0.4, 0.5, 0.6]
        ... )
    """
    if embedding is None:
        embedding = [0.5] * 5  # Default normalized embedding

    AGENT_SPEAKERS[name] = {
        "speaker_id": speaker_id,
        "agent_name": agent_name,
        "description": description,
        "embedding": embedding,
    }
    logger.info(f"Registered new agent: {name} -> {speaker_id} ({agent_name})")


__all__ = [
    "get_speaker_id",
    "get_speaker_embedding",
    "get_agent_info",
    "list_agents",
    "register_agent",
    "AGENT_SPEAKERS",
    "DEFAULT_SPEAKER",
]
