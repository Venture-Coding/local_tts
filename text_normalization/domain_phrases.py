"""BFSI domain-specific phrase detection and classification.

Detects compliance-critical phrases, product names, and regulatory language
for special handling in TTS synthesis (emphasis, pause management, etc.).

Used downstream for phoneme-level control and prosody management.
"""

import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# Domain-specific phrases organized by category
_DOMAIN_PHRASES: Dict[str, List[str]] = {
    "fraud_alerts": [
        "fraud alert",
        "suspicious activity",
        "suspicious transaction",
        "unauthorised access",
        "account compromised",
        "unusual activity detected",
        "potential fraud",
        "fraudulent transaction",
    ],
    "account_actions": [
        "account locked",
        "account closed",
        "account suspended",
        "account frozen",
        "account cancelled",
        "account deactivated",
        "account restricted",
    ],
    "compliance_notices": [
        "please confirm",
        "verify your identity",
        "update your details",
        "review your account",
        "check your balance",
        "confirm your address",
        "update your contact",
    ],
    "transaction_terms": [
        "chargeback",
        "refund",
        "reversal",
        "pending transaction",
        "declined",
        "failed transaction",
        "cancelled transaction",
    ],
    "security_terms": [
        "account number",
        "card number",
        "one time password",
        "security code",
        "pin code",
        "password reset",
        "two factor authentication",
    ],
    "product_names": [
        "savings account",
        "transaction account",
        "home loan",
        "personal loan",
        "credit card",
        "debit card",
        "investment account",
        "superannuation",
    ],
    "regulatory_phrases": [
        "this call may be recorded",
        "for quality and compliance",
        "privacy notice",
        "terms and conditions",
        "financial advice",
        "product disclosure",
        "financial services guide",
    ],
}

# Flat list for quick lookup
_ALL_PHRASES: List[str] = []
for category_phrases in _DOMAIN_PHRASES.values():
    _ALL_PHRASES.extend(category_phrases)


def find_domain_phrases(text: str) -> List[str]:
    """Find domain-specific phrases in text.

    Args:
        text: Input text to analyze

    Returns:
        List of detected phrases (canonical form, no duplicates)

    Example:
        >>> find_domain_phrases("We detected a suspicious transaction and account locked.")
        ['suspicious transaction', 'account locked']
    """
    if not text or not isinstance(text, str):
        logger.warning("Input text is empty or not a string")
        return []

    found = []
    lower = text.lower()

    for phrase in _ALL_PHRASES:
        if phrase in lower and phrase not in found:
            found.append(phrase)

    logger.debug(f"Found {len(found)} domain phrases in text")
    return found


def find_phrases_by_category(text: str, category: str) -> List[str]:
    """Find phrases in a specific category.

    Args:
        text: Input text to analyze
        category: Category name (e.g., 'fraud_alerts', 'compliance_notices')

    Returns:
        List of detected phrases in that category

    Raises:
        ValueError: If category not found

    Example:
        >>> find_phrases_by_category("Account locked. Fraud alert.", 'fraud_alerts')
        ['fraud alert']
    """
    if category not in _DOMAIN_PHRASES:
        available = list(_DOMAIN_PHRASES.keys())
        raise ValueError(f"Category '{category}' not found. Available: {available}")

    if not text or not isinstance(text, str):
        return []

    found = []
    lower = text.lower()

    for phrase in _DOMAIN_PHRASES[category]:
        if phrase in lower and phrase not in found:
            found.append(phrase)

    logger.debug(f"Found {len(found)} phrases in category '{category}'")
    return found


def classify_phrase(phrase: str) -> Optional[str]:
    """Classify a phrase to its category.

    Args:
        phrase: Phrase to classify

    Returns:
        Category name, or None if not found

    Example:
        >>> classify_phrase("account locked")
        'account_actions'
    """
    phrase_lower = phrase.lower()

    for category, phrases in _DOMAIN_PHRASES.items():
        if phrase_lower in phrases:
            return category

    logger.debug(f"Phrase '{phrase}' not classified")
    return None


def add_domain_phrase(category: str, phrase: str) -> None:
    """Register a new domain-specific phrase (extensible).

    Args:
        category: Category to add to
        phrase: Phrase string

    Raises:
        ValueError: If category not found

    Example:
        >>> add_domain_phrase("fraud_alerts", "unusual login location")
    """
    if category not in _DOMAIN_PHRASES:
        raise ValueError(f"Category '{category}' not found.")

    phrase_lower = phrase.lower()
    if phrase_lower not in _DOMAIN_PHRASES[category]:
        _DOMAIN_PHRASES[category].append(phrase_lower)
        _ALL_PHRASES.append(phrase_lower)
        logger.info(f"Registered domain phrase: {phrase_lower} -> {category}")


def list_categories() -> List[str]:
    """Return available phrase categories."""
    return list(_DOMAIN_PHRASES.keys())


def get_category_phrases(category: str) -> List[str]:
    """Get all phrases in a category.

    Args:
        category: Category name

    Returns:
        List of phrases

    Raises:
        ValueError: If category not found
    """
    if category not in _DOMAIN_PHRASES:
        raise ValueError(f"Category '{category}' not found.")
    return _DOMAIN_PHRASES[category].copy()


if __name__ == "__main__":
    # Demo
    test_text = "We detected a suspicious transaction and account locked. Fraud alert! Update your contact details immediately."
    print("Phrases found:", find_domain_phrases(test_text))
    print("Fraud alerts:", find_phrases_by_category(test_text, "fraud_alerts"))
    print("Classification of 'account locked':", classify_phrase("account locked"))
