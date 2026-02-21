#!/usr/bin/env python3
"""Generate synthetic Australian-accent TTS dataset with OpenVoice2 hooks.

Creates synthetic speech samples from BFSI templates and manages dataset
with 60% real: 40% synthetic ratio for balanced training data.

Dataset structure:
    datasets/
    ├── metadata.csv
    ├── datasets/
    │   ├── real_au/
    │   └── synthetic_au/

Usage:
    python scripts/generate_dataset.py --count 100 \\
                                       --agent professional_male \\
                                       --output-dir datasets/datasets/synthetic_au
"""

import argparse
import csv
import hashlib
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from tts_core import AcousticModel, get_agent_info, list_agents
from text_normalization import (
    expand_abbreviations,
    expand_numbers_in_text,
    augment_synthetic,
)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure logging."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


# BFSI domain templates for synthetic data generation
BFSI_TEMPLATES: Dict[str, List[str]] = {
    "account_balance": [
        "Your account balance is {amount}",
        "Your current balance is {amount}",
        "The balance in your account is {amount}",
        "Your available balance is {amount}",
    ],
    "transaction_alert": [
        "A transaction of {amount} has been processed from your account",
        "We have processed a payment of {amount} from your account",
        "Transaction alert: {amount} has been deducted from your account",
        "Payment notification: {amount} was deducted",
    ],
    "kyc_reminder": [
        "Please complete your Know Your Customer verification",
        "Your Know Your Customer check is pending. Please update your details",
        "We need to complete your Know Your Customer process",
        "Please submit your Know Your Customer documentation",
    ],
    "otp_request": [
        "Your One Time Password is {otp}",
        "Your OTP is {otp}. Do not share this with anyone",
        "For verification, your One Time Password is {otp}",
        "Your security code is {otp}",
    ],
    "fraud_alert": [
        "We have detected a suspicious transaction on your account",
        "Your account has unusual activity. Please review immediately",
        "A potential fraud alert has been triggered on your account",
        "Suspicious activity detected. Please verify your recent transactions",
    ],
    "compliance_notice": [
        "This call may be recorded for quality and compliance purposes",
        "For your protection, this conversation may be recorded",
        "Please note: This call is recorded for compliance and quality assurance",
        "This service is recorded for training and compliance verification",
    ],
}


def generate_templates(
    template_category: str,
    count: int = 10,
    variables: Optional[Dict[str, List[str]]] = None,
) -> List[str]:
    """Generate text samples from templates with variable substitution.

    Args:
        template_category: Template category (account_balance, otp_request, etc.)
        count: Number of samples to generate
        variables: Dict of variable_name -> list of possible values

    Returns:
        List of generated text samples
    """
    logger = logging.getLogger(__name__)

    if template_category not in BFSI_TEMPLATES:
        logger.warning(f"Template category '{template_category}' not found")
        return []

    templates = BFSI_TEMPLATES[template_category]
    if not variables:
        variables = {
            "amount": ["1,234.50", "5,000", "twelve hundred and five dollars"],
            "otp": ["482913", "776543", "123456"],
        }

    samples = []
    for i in range(count):
        template = templates[i % len(templates)]
        sample = template

        # Substitute variables
        for var_name, var_values in variables.items():
            placeholder = "{" + var_name + "}"
            value = var_values[i % len(var_values)]
            sample = sample.replace(placeholder, value)

        samples.append(sample)

    logger.info(f"Generated {len(samples)} samples from '{template_category}'")
    return samples


def synthesize_and_save(
    texts: List[str],
    agent: str,
    output_dir: Path,
    model_name: str = "tts_models/en/vctk/vits",
    use_gpu: bool = True,
    continue_on_error: bool = True,
) -> List[Dict]:
    """Synthesize texts to WAV files and return metadata.

    Args:
        texts: List of text samples
        agent: Agent persona name
        output_dir: Directory to save WAV files
        model_name: Coqui TTS model
        use_gpu: Enable GPU
        continue_on_error: Skip failures instead of raising

    Returns:
        List of metadata dicts with file_path, speaker_id, transcript

    Raises:
        RuntimeError: If synthesis fails and continue_on_error=False
    """
    logger = logging.getLogger(__name__)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Initializing model: {model_name}")
    try:
        model = AcousticModel(model_name=model_name, use_gpu=use_gpu)
        agent_info = get_agent_info(agent)
        speaker_id = agent_info["speaker_id"]
    except Exception as e:
        logger.error(f"Failed to initialize model: {e}")
        raise RuntimeError(f"Model initialization failed: {e}")

    metadata_list = []

    for idx, text in enumerate(texts):
        try:
            # Normalize text
            normalized = expand_abbreviations(text)
            normalized = expand_numbers_in_text(normalized)

            # Generate filename
            text_hash = hashlib.sha1(normalized.encode()).hexdigest()[:8]
            filename = f"synthetic_{agent}_{idx:04d}_{text_hash}.wav"
            output_path = output_dir / filename

            logger.info(f"[{idx + 1}/{len(texts)}] Synthesizing: {text[:60]}...")

            # Synthesize
            model.synthesize(
                text=normalized,
                speaker=speaker_id,
                output_path=str(output_path),
                metadata={"agent": agent, "index": idx},
            )

            # Record metadata
            metadata_list.append(
                {
                    "file_path": str(output_path.relative_to(output_dir.parent.parent)),
                    "speaker_id": speaker_id,
                    "real_or_synth": "synth",
                    "transcript": normalized,
                }
            )
            logger.debug(f"Saved: {output_path}")

        except Exception as e:
            logger.error(f"Synthesis failed for text {idx}: {e}")
            if not continue_on_error:
                raise

    logger.info(f"Synthesis complete: {len(metadata_list)}/{len(texts)} samples")
    return metadata_list


def save_metadata_csv(
    metadata_list: List[Dict],
    output_path: Path,
    append: bool = False,
) -> None:
    """Save metadata to CSV file.

    Args:
        metadata_list: List of metadata dicts
        output_path: CSV file path
        append: Append to existing file instead of overwriting
    """
    logger = logging.getLogger(__name__)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mode = "a" if (append and output_path.exists()) else "w"
    file_exists = output_path.exists()

    try:
        with open(output_path, mode, newline="") as f:
            fieldnames = ["file_path", "speaker_id", "real_or_synth", "transcript"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)

            # Write header only if new file
            if mode == "w" or not file_exists:
                writer.writeheader()

            writer.writerows(metadata_list)

        logger.info(f"Saved metadata: {output_path} ({len(metadata_list)} records)")
    except Exception as e:
        logger.error(f"Failed to save metadata CSV: {e}")
        raise IOError(f"CSV write failed: {e}")


def main():
    """CLI for dataset generation."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic BFSI dataset with TTS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate 100 samples with professional_male agent
  python scripts/generate_dataset.py --count 100 --agent professional_male

  # Generate from specific template category
  python scripts/generate_dataset.py --count 50 \\
    --agent friendly_female \\
    --template account_balance

  # Save to custom directory
  python scripts/generate_dataset.py --count 50 \\
    --output-dir datasets/datasets/synthetic_au \\
    --metadata-csv datasets/metadata.csv
        """,
    )

    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of samples to generate (default: 10)",
    )
    parser.add_argument(
        "--agent",
        default="neutral_male",
        help=f"Agent persona. Available: {', '.join(list_agents())}",
    )
    parser.add_argument(
        "--template",
        default=None,
        help=f"Template category. Available: {', '.join(BFSI_TEMPLATES.keys())}",
    )
    parser.add_argument(
        "--output-dir",
        default="datasets/datasets/synthetic_au",
        help="Output directory for WAV files",
    )
    parser.add_argument(
        "--metadata-csv",
        default="datasets/metadata.csv",
        help="CSV file to save metadata",
    )
    parser.add_argument(
        "--model",
        default="tts_models/en/vctk/vits",
        help="Coqui TTS model name",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU",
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

    logger = setup_logging(args.log_level)
    logger.debug(f"Arguments: {args}")

    try:
        # Generate templates
        if args.template:
            text_samples = generate_templates(args.template, count=args.count)
        else:
            # Generate from multiple templates
            text_samples = []
            per_template = max(1, args.count // len(BFSI_TEMPLATES))
            for category in list(BFSI_TEMPLATES.keys())[:
                args.count // per_template + 1
            ]:
                text_samples.extend(generate_templates(category, count=per_template))
            text_samples = text_samples[: args.count]

        logger.info(f"Generated {len(text_samples)} text templates")

        # Synthesize
        metadata_list = synthesize_and_save(
            texts=text_samples,
            agent=args.agent,
            output_dir=args.output_dir,
            model_name=args.model,
            use_gpu=not args.no_gpu,
        )

        # Save metadata
        save_metadata_csv(
            metadata_list,
            Path(args.metadata_csv),
            append=True,
        )

        logger.info(f"✓ Dataset generation complete: {len(metadata_list)} samples")

    except Exception as e:
        logger.error(f"Dataset generation failed: {e}", exc_info=args.verbose)
        sys.exit(1)


if __name__ == "__main__":
    main()
