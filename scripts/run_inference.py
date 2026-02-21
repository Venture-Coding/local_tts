#!/usr/bin/env python3
"""CLI for TTS inference with text normalization and multi-speaker support.

Synthesizes text to speech using Coqui TTS with BFSI-domain text preprocessing.

Usage:
    python scripts/run_inference.py --text "Your account balance is twelve hundred and five dollars" \\
                                     --agent professional_male \\
                                     --out sample.wav

    python scripts/run_inference.py --text "Complete your KYC verification" \\
                                     --agent friendly_female \\
                                     --model tts_models/en/vctk/vits \\
                                     --out output.wav
"""

import argparse
import logging
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from tts_core import AcousticModel, get_speaker_id, list_agents
from text_normalization import (
    expand_abbreviations,
    expand_numbers_in_text,
    find_domain_phrases,
)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure logging with timestamps and levels."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


def preprocess_text(text: str, verbose: bool = False) -> str:
    """Apply BFSI text normalization pipeline.

    Args:
        text: Raw input text
        verbose: Log normalization steps

    Returns:
        Normalized text ready for TTS
    """
    logger = logging.getLogger(__name__)

    if verbose:
        logger.info(f"Original text: {text}")

    # Step 1: Expand abbreviations
    text = expand_abbreviations(text)
    if verbose:
        logger.info(f"After abbreviation expansion: {text}")

    # Step 2: Expand numbers
    text = expand_numbers_in_text(text)
    if verbose:
        logger.info(f"After number expansion: {text}")

    # Step 3: Detect domain phrases (for logging/compliance)
    phrases = find_domain_phrases(text)
    if phrases and verbose:
        logger.info(f"Detected domain phrases: {phrases}")

    return text


def run_inference(
    text: str,
    agent: str = "neutral_male",
    model_name: str = "tts_models/en/vctk/vits",
    output_path: str = "sample.wav",
    normalize: bool = True,
    use_gpu: bool = True,
    verbose: bool = False,
) -> bool:
    """Perform TTS synthesis.

    Args:
        text: Text to synthesize (raw or normalized)
        agent: Agent persona (professional_male, friendly_female, etc.)
        model_name: Coqui TTS model identifier
        output_path: Output WAV file path
        normalize: Apply BFSI text preprocessing
        use_gpu: Enable GPU acceleration
        verbose: Verbose logging

    Returns:
        True if successful, False otherwise
    """
    logger = logging.getLogger(__name__)

    # Input validation
    if not text or not isinstance(text, str):
        logger.error("Text must be a non-empty string")
        return False

    try:
        # Preprocess text
        if normalize:
            text = preprocess_text(text, verbose=verbose)
        logger.info(f"Processing: '{text[:80]}{'...' if len(text) > 80 else ''}'")

        # Resolve agent to speaker ID
        try:
            speaker_id = get_speaker_id(agent)
            logger.info(f"Agent '{agent}' -> speaker '{speaker_id}'")
        except ValueError as e:
            logger.error(str(e))
            return False

        # Initialize acoustic model
        logger.info(f"Loading model: {model_name}")
        model = AcousticModel(
            model_name=model_name,
            use_gpu=use_gpu,
        )

        # Check available speakers
        available_speakers = model.get_speakers()
        if available_speakers:
            logger.debug(f"Available speakers: {available_speakers}")
            if speaker_id not in available_speakers:
                logger.warning(
                    f"Speaker '{speaker_id}' may not be available in this model. "
                    f"Attempting synthesis anyway."
                )

        # Synthesize
        logger.info(f"Synthesizing with speaker '{speaker_id}'...")
        model.synthesize(
            text=text,
            speaker=speaker_id,
            output_path=output_path,
            metadata={"agent": agent, "model": model_name},
        )

        logger.info(f"✓ Synthesis complete: {output_path}")
        return True

    except Exception as e:
        logger.error(f"Synthesis failed: {e}", exc_info=verbose)
        return False


def main():
    """Parse arguments and run inference."""
    parser = argparse.ArgumentParser(
        description="BFSI TTS inference CLI with text normalization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Simple synthesis
  python scripts/run_inference.py --text "Hello world"

  # Account balance example (BFSI)
  python scripts/run_inference.py \\
    --text "Your account balance is twelve hundred and five dollars" \\
    --agent professional_male \\
    --out balance.wav

  # KYC update (with abbreviation expansion)
  python scripts/run_inference.py \\
    --text "Please complete your KYC verification by calling NAB" \\
    --agent friendly_female \\
    --out kyc.wav

  # Disable GPU (slower, more portable)
  python scripts/run_inference.py \\
    --text "Call our support team" \\
    --agent neutral_male \\
    --no-gpu \\
    --out output.wav
        """,
    )

    parser.add_argument(
        "--text",
        required=True,
        help="Text to synthesize",
    )
    parser.add_argument(
        "--agent",
        default="neutral_male",
        help=f"Agent persona. Available: {', '.join(list_agents())}",
    )
    parser.add_argument(
        "--out",
        default="sample.wav",
        help="Output WAV file path (default: sample.wav)",
    )
    parser.add_argument(
        "--model",
        default="tts_models/en/vctk/vits",
        help="Coqui TTS model name",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Skip BFSI text preprocessing (abbreviations, number expansion)",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU acceleration (use CPU)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose logging",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    logger.debug(f"Arguments: {args}")

    # Run synthesis
    success = run_inference(
        text=args.text,
        agent=args.agent,
        model_name=args.model,
        output_path=args.out,
        normalize=not args.no_normalize,
        use_gpu=not args.no_gpu,
        verbose=args.verbose,
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
