#### Local TTS Project

Production-ready, BFSI-focused, multi-speaker, Australian-accent Text-to-Speech system using Coqui TTS.

## Features

- **Multi-speaker synthesis**: 4+ agent personas with distinct speaker embeddings
- **BFSI domain specialization**: 
  - Abbreviation expansion (KYC, NAB, IFSC, etc.)
  - Currency and number formatting for Australian English
  - Domain-specific phrase detection (fraud alerts, account actions, compliance notices)
- **Mac M2 / MPS GPU support**: Optimized for Apple Silicon with CUDA/CPU fallback
- **Deterministic output**: Compliance-safe synthesis with logging
- **Modular architecture**: Swappable vocoders (HiFiGAN, future extensibility)
- **Dataset generation**: OpenVoice2-style synthetic augmentation with 60:40 real:synth ratio

## Installation

### Requirements
- Python 3.8+
- PyTorch 2.0+ (with MPS/CUDA support)
- macOS / Linux / Windows

### Setup

```bash
# Clone/navigate to repo
cd local_tts

# Create virtual environment
python -m venv venv
source venv/bin/activate  # macOS/Linux
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

**First-time note:** Coqui TTS model (~1 GB) downloads on first `synthesize()` call. Subsequent runs are fast.

## Quick Start

### 1. Simple Synthesis (CLI)

```bash
# Synthesize account balance announcement
python scripts/run_inference.py \
  --text "Your account balance is twelve hundred and five dollars" \
  --agent professional_male \
  --out balance.wav

# KYC reminder (abbreviations auto-expanded)
python scripts/run_inference.py \
  --text "Please complete your KYC verification" \
  --agent friendly_female \
  --out kyc.wav

# OTP delivery with digit-by-digit pronunciation
python scripts/run_inference.py \
  --text "Your One Time Password is four eight two nine one three" \
  --agent neutral_male \
  --out otp.wav
```

### 2. Python API

```python
from tts_core import AcousticModel, get_agent_info, list_agents
from text_normalization import expand_abbreviations, expand_numbers_in_text, format_otp

# List available agents
print(list_agents())
# Output: ['professional_male', 'friendly_female', 'neutral_male', 'professional_female']

# Get agent details
info = get_agent_info('professional_male')
print(info['agent_name'])  # "Professional Banking Officer"

# Initialize model
model = AcousticModel(use_gpu=True)

# Preprocess text
text = "Your balance is $1,234.50"
text = expand_abbreviations(text)
text = expand_numbers_in_text(text)
# Result: "Your balance is one thousand two hundred and thirty-four dollars and fifty cents"

# Synthesize
model.synthesize(
    text=text,
    speaker='p225',  # Professional male
    output_path='output.wav'
)

# Or get waveform for downstream processing
waveform = model.synthesize(text=text, speaker='p225')
model.save_wav(waveform, 'output.wav')
```

### 3. Jupyter Notebook

```bash
# Open interactive demo
jupyter notebook notebooks/quick_test.ipynb
```

Demonstrates:
- Text normalization pipeline
- Multi-speaker synthesis
- Audio playback in Jupyter
- Agent persona information

## Available Agents (Personas)

| Agent | Speaker ID | Use Case | Description |
|-------|-----------|----------|-------------|
| `professional_male` | p225 | Account updates, compliance notices | Formal, authoritative voice |
| `friendly_female` | p226 | Customer support, inquiries | Warm, approachable tone |
| `neutral_male` | p227 | Standard announcements | Clear, neutral pronunciation |
| `professional_female` | p228 | Investment advice, advisory | Confident, knowledgeable |

## Text Normalization Pipeline

### 1. Abbreviation Expansion
Converts BFSI acronyms to full forms:

```python
from text_normalization import expand_abbreviations

text = "Complete KYC using IFSC. NAB is regulated by ASIC."
# Output: "Complete Know Your Customer using Indian Financial System Code. National Australia Bank is regulated by Australian Securities and Investments Commission."
```

**Supported abbreviations**: KYC, AML, IFSC, NAB, SWIFT, ASIC, AUSTRAC, OTP, CVV, etc. (40+ BFSI terms)

### 2. Number Formatting
Converts digits/currency to Australian English:

```python
from text_normalization import format_money, format_otp, expand_numbers_in_text

# Currency
format_money(1205.50)  
# Output: "one thousand two hundred and five dollars and fifty cents"

# OTP (digit-by-digit)
format_otp('482913')  
# Output: "four eight two nine one three"

# Mixed text
expand_numbers_in_text("Balance: $1,234.50, OTP: 482913")
# Smart expansion with decimal handling
```

### 3. Domain Phrase Detection
Identifies compliance-critical phrases for special handling:

```python
from text_normalization import find_domain_phrases, find_phrases_by_category

text = "We detected a suspicious transaction and account locked."
find_domain_phrases(text)
# Output: ['suspicious transaction', 'account locked']

find_phrases_by_category(text, 'fraud_alerts')
# Output: ['suspicious transaction']
```

**Categories**: fraud_alerts, account_actions, compliance_notices, transaction_terms, security_terms, product_names, regulatory_phrases

## Dataset Generation

### Generate Synthetic BFSI Dataset (60:40 real:synth)

```bash
# Generate 100 synthetic samples
python scripts/generate_dataset.py \
  --count 100 \
  --agent professional_male \
  --template account_balance \
  --output-dir datasets/datasets/synthetic_au \
  --metadata-csv datasets/metadata.csv

# Generates WAV files and updates metadata.csv
# Templates: account_balance, transaction_alert, kyc_reminder, otp_request, fraud_alert, compliance_notice
```

**Metadata schema** (`datasets/metadata.csv`):
```csv
file_path,speaker_id,real_or_synth,transcript
datasets/datasets/synthetic_au/synthetic_professional_male_0001_a1b2c3d4.wav,p225,synth,"Your account balance is one thousand two hundred and five dollars"
```

## Model Training

### Fine-tune on Local Dataset

```bash
# Train from scratch
python scripts/train_model.py \
  --output-model-dir models/au_tts_v1 \
  --epochs 50 \
  --batch-size 16 \
  --learning-rate 0.001

# Resume from checkpoint
python scripts/train_model.py \
  --resume models/au_tts_v1/checkpoint_epoch_010.pth \
  --epochs 100

# Use CPU (slower but portable)
python scripts/train_model.py \
  --no-gpu \
  --batch-size 8 \
  --epochs 10
```

**Output**: Model checkpoints saved to `models/` directory with compliance logging

## Project Structure

```
local_tts/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── tts_core/
│   ├── __init__.py                     # Package exports
│   ├── acoustic_model.py               # AcousticModel class (Coqui TTS wrapper)
│   ├── vocoder.py                      # VocoderModel (HiFiGAN integration)
│   └── multi_speaker.py                # Agent registry + embeddings
├── text_normalization/
│   ├── __init__.py                     # Package exports
│   ├── number_formatter.py             # Currency, OTP, numeric expansion
│   ├── abbreviation_handler.py         # BFSI acronym expansion
│   ├── domain_phrases.py               # Domain-specific phrase detection
│   └── synthetic_hooks.py              # OpenVoice2 hooks
├── scripts/
│   ├── run_inference.py                # TTS CLI (main entry point)
│   ├── generate_dataset.py             # Synthetic dataset generation
│   └── train_model.py                  # Fine-tuning script
├── datasets/
│   ├── metadata.csv                    # Dataset manifest
│   └── datasets/
│       ├── real_au/                    # Real Australian speech (if available)
│       └── synthetic_au/               # Generated synthetic samples
├── notebooks/
│   └── quick_test.ipynb                # Interactive demo
└── models/                             # Trained model checkpoints
```

## Performance & Compatibility

### Tested Environments
- **macOS 13+** (M1/M2 with MPS acceleration)
- **Ubuntu 20.04+** (CUDA 11.8+)
- **Windows 10/11** (CPU mode)

### Inference Speed (Approximate)
| Device | Model | Speed |
|--------|-------|-------|
| Mac M2 (MPS) | VITS | ~2-3x real-time |
| NVIDIA RTX 3090 | VITS | ~5-10x real-time |
| CPU (Intel i7) | VITS | ~0.5-1x real-time |

*First synthesis download model (~1 GB). Subsequent runs use cached model.*

## Configuration & Extensibility

### Add Custom Agent

```python
from tts_core import register_agent

register_agent(
    name="australian_specialist",
    speaker_id="p230",
    agent_name="Australian Banking Specialist",
    description="Local Australian accent for regional support",
    embedding=[0.7, 0.3, 0.4, 0.5, 0.6]
)
```

### Add Custom Abbreviation

```python
from text_normalization import add_abbreviation

add_abbreviation("MYBANK", "My Bank Limited")
# "Contact MYBANK" -> "Contact My Bank Limited"
```

### Add Domain Phrase Category

```python
from text_normalization import add_domain_phrase

add_domain_phrase("fraud_alerts", "unusual login location")
```

### Switch Vocoders

```python
from tts_core import VocoderModel

# Default HiFiGAN
vocoder = VocoderModel()

# Or use different vocoder (when available)
vocoder = VocoderModel(
    vocoder_name="vocoder_models/universal/libri-tts/hifigan_v2"
)
```

## Logging & Compliance

All synthesis calls log:
- Input text and speaker ID
- Detected domain phrases
- Processing duration
- Output file path

**Example log**:
```
2026-03-22 14:32:15 - tts_core.acoustic_model - INFO - Synthesizing (45 chars) with speaker=p225
2026-03-22 14:32:15 - text_normalization.domain_phrases - DEBUG - Found 0 domain phrases in text
2026-03-22 14:32:18 - tts_core.acoustic_model - INFO - Saved synthesis to sample.wav
```

Enable verbose logging:
```bash
python scripts/run_inference.py --text "..." --verbose --log-level DEBUG
```

## Troubleshooting

### Issue: "Module not found" on import
```bash
# Ensure you're in the correct directory and venv is activated
cd local_tts
source venv/bin/activate
python -c "from tts_core import AcousticModel; print('OK')"
```

### Issue: GPU not detected (Mac M2)
```bash
python -c "import torch; print(torch.backends.mps.is_available())"
# Should print: True

# If False, reinstall PyTorch for MPS:
pip install torch torchvision torchaudio
```

### Issue: Synthesis is slow (CPU-only)
- Use `--no-gpu` flag only if necessary
- Precompile model once: `python scripts/run_inference.py --text "warmup"`
- For production, consider quantized or distilled models

### Issue: Out of memory (GPU)
```bash
# Reduce batch size in training
python scripts/train_model.py --batch-size 4

# Or use CPU
python scripts/train_model.py --no-gpu
```

## License & Attribution

- **Coqui TTS**: AGPL v3 (with commercial licenses available)
- **HiFiGAN Vocoder**: MIT License
- **VCTK Dataset**: Public domain (UK English speakers)

For BFSI production use, consult your legal team regarding Coqui TTS licensing.

## References

- [Coqui TTS Documentation](https://tts.readthedocs.io/)
- [HiFiGAN Paper](https://arxiv.org/abs/2010.05646)
- [VCTK Dataset](https://datashare.ed.ac.uk/handle/10283/3443)
- [Australian English Phonetics](https://en.wikipedia.org/wiki/Australian_English_phonology)

## Contact & Support

For issues or questions:
1. Check `README.md` troubleshooting section
2. Review example scripts: `scripts/run_inference.py`, `notebooks/quick_test.ipynb`
3. Enable verbose logging: `--verbose --log-level DEBUG`

