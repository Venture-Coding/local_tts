"""Number, currency, and OTP formatting for Australian English TTS.

Provides:
- Currency amounts (AU dollars, USD)
- OTP/reference numbers (digit-by-digit)
- Numeric amounts with decimal support
- Compliance-grade deterministic formatting
"""

import logging
import re
from typing import Optional, Tuple

from num2words import num2words

logger = logging.getLogger(__name__)

# Regex for currency amounts
_CURRENCY_RE = re.compile(r"\$\s?([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})?)")
# Regex for plain numeric amounts
_NUMBER_RE = re.compile(r"\b([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})?)\b")
# Regex for OTP/reference codes (sequences of 4+ digits or alphanumeric)
_OTP_RE = re.compile(r"\b([0-9]{4,}|[A-Z0-9]{4,})\b")


def format_money(amount: float, currency: str = "AUD") -> str:
    """Convert numeric amount to Australian English spoken form with currency.

    Args:
        amount: Numeric amount to convert
        currency: Currency code (AUD, USD). Default AUD.

    Returns:
        Spoken form with currency (e.g., 'twelve hundred and five dollars')

    Example:
        >>> format_money(1205.50)
        'one thousand two hundred and five dollars and fifty cents'
    """
    amount_rounded = round(float(amount), 2)
    whole = int(amount_rounded)
    cents = int(round((amount_rounded - whole) * 100))

    spoken_whole = num2words(whole, to="cardinal", lang="en")

    if currency.upper() == "AUD":
        unit = "dollar" if whole == 1 else "dollars"
        if cents == 0:
            return f"{spoken_whole} {unit}"
        spoken_cents = num2words(cents, to="cardinal", lang="en")
        cent_unit = "cent" if cents == 1 else "cents"
        return f"{spoken_whole} {unit} and {spoken_cents} {cent_unit}"

    if currency.upper() == "USD":
        unit = "US dollar" if whole == 1 else "US dollars"
        if cents == 0:
            return f"{spoken_whole} {unit}"
        spoken_cents = num2words(cents, to="cardinal", lang="en")
        cent_unit = "cent" if cents == 1 else "cents"
        return f"{spoken_whole} {unit} and {spoken_cents} {cent_unit}"

    if cents == 0:
        return f"{spoken_whole} {currency}"
    spoken_cents = num2words(cents, to="cardinal", lang="en")
    return f"{spoken_whole} {currency} and {spoken_cents} cents"


def format_otp(otp: str) -> str:
    """Format OTP or reference number as individual spoken digits.

    Args:
        otp: OTP string (digits or alphanumeric)

    Returns:
        Space-separated spoken digits (e.g., 'four eight two nine one three')

    Example:
        >>> format_otp('482913')
        'four eight two nine one three'
    """
    if not otp:
        raise ValueError("OTP cannot be empty")

    # Convert each character to spoken form
    spoken_parts = []
    for char in otp.upper():
        if char.isdigit():
            spoken_parts.append(num2words(int(char), to="cardinal", lang="en"))
        elif char.isalpha():
            # Spell out letters
            spoken_parts.append(f"letter {char.lower()}")
        else:
            logger.warning(f"Skipping non-alphanumeric character in OTP: {char}")

    result = " ".join(spoken_parts)
    logger.debug(f"Formatted OTP {otp} -> {result}")
    return result


def _expand_decimal_part(dec_str: str) -> str:
    """Convert decimal digits to spoken form with 'point' prefix."""
    digits_spoken = " ".join(num2words(int(d), to="cardinal", lang="en") for d in dec_str)
    return f"point {digits_spoken}"


def expand_numbers_in_text(text: str, preserve_otps: bool = True) -> str:
    """Expand numeric amounts in text to spoken forms.

    Handles:
    - Currency amounts: $1,234.50 -> 'one thousand two hundred and thirty-four dollars and fifty cents'
    - Plain numbers: 1205 -> 'one thousand two hundred and five'
    - Decimals: 123.45 -> 'one hundred and twenty-three point four five'

    Args:
        text: Input text with numeric amounts
        preserve_otps: If True, skip conversion of 4+ digit sequences (likely OTPs)

    Returns:
        Text with expanded numbers

    Example:
        >>> expand_numbers_in_text("Your balance is $1,234.50 as of 2026-03-22")
        'Your balance is one thousand two hundred and thirty-four dollars and fifty cents as of two thousand twenty-six-zero-three-twenty-two'
    """

    def replace_currency(m: re.Match) -> str:
        amount_str = m.group(1).replace(",", "")
        try:
            amount = float(amount_str)
            return format_money(amount)
        except Exception as e:
            logger.warning(f"Failed to convert currency {amount_str}: {e}")
            return m.group(0)

    def replace_number(m: re.Match) -> str:
        num_str = m.group(1).replace(",", "")
        try:
            # Check if this looks like an OTP (4+ digits)
            if preserve_otps and len(num_str.replace(".", "")) >= 4:
                logger.debug(f"Skipping potential OTP: {num_str}")
                return m.group(0)

            if "." in num_str:
                # Handle decimals
                whole, dec = num_str.split(".")
                spoken_whole = num2words(int(whole), to="cardinal", lang="en")
                spoken_dec = _expand_decimal_part(dec)
                return f"{spoken_whole} {spoken_dec}"
            else:
                # Integer
                spoken = num2words(int(num_str), to="cardinal", lang="en")
                return spoken
        except Exception as e:
            logger.warning(f"Failed to convert number {num_str}: {e}")
            return m.group(0)

    # Replace in order: currencies first, then numbers
    text = _CURRENCY_RE.sub(replace_currency, text)
    text = _NUMBER_RE.sub(replace_number, text)

    logger.debug(f"Expanded numbers in text ({len(text)} chars)")
    return text


def normalize_phone_number(phone: str, country_code: str = "AU") -> str:
    """Format phone number for TTS reading.

    Args:
        phone: Phone number string
        country_code: Country code (AU, US, etc.)

    Returns:
        Spoken form of phone number

    Example:
        >>> normalize_phone_number("+61412345678")
        'plus six one four one two three four five six seven eight'
    """
    # Remove common separators
    digits = re.sub(r"[-\s().]", "", phone)

    if country_code.upper() == "AU":
        # Handle AU format: +61 or 0, then area code, then number
        if digits.startswith("+61"):
            digits = digits[3:]
        elif digits.startswith("61"):
            digits = digits[2:]
        elif digits.startswith("0"):
            digits = digits[1:]

    # Speak each digit
    return " ".join(num2words(int(d), to="cardinal", lang="en") for d in digits if d.isdigit())


if __name__ == "__main__":
    # Demo
    print(format_money(1205.50))
    print(format_otp("482913"))
    print(expand_numbers_in_text("Your balance is $1,234.50 and OTP is 482913"))
    print(normalize_phone_number("+61412345678"))
