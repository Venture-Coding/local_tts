"""BFSI-specific abbreviation expansion for TTS normalization.

Handles banking, financial, and compliance-related abbreviations used in
Australian financial services. Designed for deterministic, compliance-safe
expansion to ensure consistent TTS output.
"""

import logging
import re
from typing import Dict, Match

logger = logging.getLogger(__name__)

# BFSI-specific abbreviations and their expansions
# Organized by category for maintainability
_ABBREVIATIONS: Dict[str, str] = {
    # Know-Your-Customer and compliance
    "KYC": "Know Your Customer",
    "AML": "Anti-Money Laundering",
    "KYB": "Know Your Business",
    "PEP": "Politically Exposed Person",
    "CDD": "Customer Due Diligence",
    "EDD": "Enhanced Due Diligence",
    # Identifiers and codes
    "IFSC": "Indian Financial System Code",
    "SWIFT": "Society for Worldwide Interbank Financial Telecommunication",
    "IBAN": "International Bank Account Number",
    "BSB": "Bank State Branch",
    "ABN": "Australian Business Number",
    "ACN": "Australian Company Number",
    "TFN": "Tax File Number",
    # Institutions
    "NAB": "National Australia Bank",
    "ANZ": "Australia and New Zealand Banking Group",
    "RBA": "Reserve Bank of Australia",
    "ASIC": "Australian Securities and Investments Commission",
    "AUSTRAC": "Australian Transaction Reports and Analysis Centre",
    # Transactions and accounts
    "OTP": "One Time Password",
    "PIN": "Personal Identification Number",
    "CVV": "Card Verification Value",
    "BPAY": "Bill Payment Service",
    "EFTPOS": "Electronic Funds Transfer at Point of Sale",
    "ATM": "Automated Teller Machine",
    "EFT": "Electronic Funds Transfer",
    "RTGS": "Real Time Gross Settlement",
    # Products and services
    "TTS": "Text To Speech",
    "IVR": "Interactive Voice Response",
    "SMS": "Short Message Service",
    "API": "Application Programming Interface",
    "SLA": "Service Level Agreement",
    "KPI": "Key Performance Indicator",
    # Financial terms
    "USD": "US dollars",
    "AUD": "Australian dollars",
    "FX": "Foreign Exchange",
    "APR": "Annual Percentage Rate",
    "p.a.": "per annum",
    "p/a": "per annum",
    # General
    "AU": "Australia",
    "AU/NZ": "Australia and New Zealand",
    "V": "versus",
    "vs": "versus",
    "i.e.": "that is",
    "e.g.": "for example",
}

# Case-insensitive lookup map (preserves original dictionary for introspection)
_ABBREVIATIONS_CI: Dict[str, str] = {k.upper(): v for k, v in _ABBREVIATIONS.items()}


def expand_abbreviations(text: str) -> str:
    """Replace known BFSI abbreviations with their expanded forms.

    Replacement is done with word-boundary matching and is case-insensitive.
    The replacement preserves the original token's casing when possible.

    Args:
        text: Input text with abbreviations

    Returns:
        Text with abbreviations expanded

    Example:
        >>> expand_abbreviations("Please complete KYC. Use IFSC to transfer to NAB.")
        'Please complete Know Your Customer. Use Indian Financial System Code to transfer to National Australia Bank.'
    """
    if not text or not isinstance(text, str):
        logger.warning("Input text is empty or not a string")
        return text

    def repl(m: Match) -> str:
        original = m.group(0)
        key = original.upper()
        replacement = _ABBREVIATIONS_CI.get(key)

        if not replacement:
            return original

        # Preserve casing of the original token
        if original.isupper():
            return replacement.upper()
        if original.islower():
            return replacement.lower()
        if original.istitle() or (len(original) > 0 and original[0].isupper()):
            return replacement.title()
        return replacement

    if not _ABBREVIATIONS:
        logger.warning("Abbreviation dictionary is empty")
        return text

    # Sort keys by length descending to prefer longer matches first
    # E.g., "AUSTRAC" before "AU", "p.a." before "a"
    keys_sorted = sorted(_ABBREVIATIONS.keys(), key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in keys_sorted) + r")\b",
        flags=re.IGNORECASE,
    )

    result = pattern.sub(repl, text)
    logger.debug(f"Expanded abbreviations in {len(text)} chars")
    return result


def add_abbreviation(short: str, expanded: str) -> None:
    """Register a new abbreviation (extensible for custom terms).

    Args:
        short: Abbreviation (e.g., 'MYBANK')
        expanded: Expanded form (e.g., 'My Bank Limited')

    Example:
        >>> add_abbreviation("MYBANK", "My Bank Limited")
        >>> expand_abbreviations("Contact MYBANK for help.")
        'Contact My Bank Limited for help.'
    """
    _ABBREVIATIONS[short.upper()] = expanded
    _ABBREVIATIONS_CI[short.upper()] = expanded
    logger.info(f"Registered abbreviation: {short} -> {expanded}")


def get_abbreviations() -> Dict[str, str]:
    """Return current abbreviation dictionary for inspection."""
    return _ABBREVIATIONS.copy()


if __name__ == "__main__":
    # Demo
    demo_text = "Please complete KYC. Use IFSC to transfer to NAB. OTP: 482913. NAB is regulated by ASIC."
    print(expand_abbreviations(demo_text))
