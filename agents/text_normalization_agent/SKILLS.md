---
name: "Text Normalization & BFSI Agent"
description: "Implements domain-specific preprocessing, number formatting, abbreviations, and synthetic data hooks"
type: "local"
---

# Text Normalization & BFSI Agent Skills

**Purpose:**  
Handle all BFSI-specific text preprocessing, ensuring deterministic, compliant TTS output. Includes number expansion, product terms, abbreviations, and hooks for synthetic Australian-accent speech augmentation.

---

## Tasks / Responsibilities

### 1️⃣ Number & Money Formatting

- Convert numeric amounts to spoken Australian English  
- Example: `1205 -> "twelve hundred and five dollars"`  
- OTP / account numbers expansion: `482913 -> "four eight two nine one three"`  

**Example: `text_normalization/number_formatter.py`**
```python
from num2words import num2words

def format_money(amount):
    spoken = num2words(amount, to='cardinal', lang='en', variant='au')
    return f"{spoken} dollars"

def format_otp(otp):
    return " ".join(list(str(otp)))
````

---

### 2️⃣ Abbreviation & Product Handling

* Expand BFSI abbreviations: KYC, IFSC, NAB, etc.
* Handle product names & regulatory phrases:

  * Offset account, Term deposit, Superannuation
  * Regulatory disclaimer: "This call may be recorded for quality and compliance purposes"

**Example: `text_normalization/abbreviation_handler.py`**

```python
abbreviations = {
    "KYC": "Know Your Customer",
    "IFSC": "Indian Financial System Code",
}

def expand_abbreviation(text):
    for abbr, full in abbreviations.items():
        text = text.replace(abbr, full)
    return text
```

---

### 3️⃣ Domain-Specific Phrases

* Suburb / location names
* Emotional escalation phrases for BFSI (fraud alert, account locked)
* Ensure deterministic prosody for sensitive content

**Example: `text_normalization/domain_phrases.py`**

```python
domain_phrases = [
    "fraud alert",
    "account locked",
    "suspicious transaction"
]
```

---

### 4️⃣ Synthetic Data Hooks

* Interface with OpenVoice2 for Australian accent augmentation
* Maintain 60:40 real:synth ratio
* Filter robotic or unnatural outputs

**Example:** placeholder function

```python
def augment_synthetic(text_list, speaker_embedding):
    # Use OpenVoice2 or similar model
    # Return synthetic audio with speaker_embedding
    pass
```

---

### 5️⃣ Dataset Metadata

* Manage metadata CSV: file_path, speaker_id, real_or_synth, transcript
* Store in `datasets/metadata.csv` for training/fine-tuning

**Example header:**

```
file_path,speaker_id,real_or_synth,transcript
```

---

### Notes

* Keep preprocessing separate from acoustic model for modularity
* Deterministic output is critical for BFSI compliance
* Modular hooks allow later integration of multi-agent voices and personality

```
