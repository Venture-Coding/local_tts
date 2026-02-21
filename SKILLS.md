# Multi-Agent Local TTS System – Skills Overview

This SKILLS.md defines three agents for the `local_tts` project. Each agent has a clear responsibility to enable modular development of a BFSI-focused, Australian-accent TTS pipeline.

---

## 1️⃣ Agent: Project Setup Agent

**Purpose:** Bootstrap the project structure, initial files, dependencies, and VS Code readiness.

**Skills / Responsibilities:**
- Create folder structure:
local_tts/
├── SKILLS.md
├── README.md
├── requirements.txt
├── setup.py
├── tts_core/
├── text_normalization/
├── datasets/
├── scripts/
└── notebooks/
- Generate starter files:
- `README.md` with high-level project description
- `requirements.txt` with PyTorch, Coqui TTS, HuggingFace, and other essentials
- `setup.py` for pip-installable project (optional)
- Ensure VS Code Agent recognizes the project and can navigate all folders
- Create placeholder `__init__.py` files in Python modules
- Provide starter `notebooks/quick_test.ipynb` for experimentation

**Output Examples:**
- `requirements.txt`
- `README.md`  
- Empty modules with `__init__.py`  
- VS Code workspace ready for further coding

---

## 2️⃣ Agent: Core TTS Agent

**Purpose:** Implement and manage all acoustic and vocoder model logic, including multi-speaker support and inference.

**Skills / Responsibilities:**
- Load Coqui TTS pretrained models (multi-speaker VITS)
- Fine-tune on small AU English datasets
- Support modular speaker embeddings for multiple agents
- Implement vocoder layer (HiFiGAN / Multi-Band MelGAN) for waveform generation
- Provide inference API:
- `tts_core.acoustic_model.py` → `synthesize(text, speaker)`  
- `tts_core.vocoder.py` → waveform conversion  
- `tts_core/multi_speaker.py` → speaker embedding management
- Export and save audio (`.wav`) reliably
- Ensure compatibility with Mac M2 / PyTorch MPS backend
- Logging, error handling, and low-latency inference
- Hook points for synthetic data augmentation (OpenVoice2)

**Output Examples:**
- `tts_core/acoustic_model.py`
- `tts_core/vocoder.py`
- `tts_core/multi_speaker.py`
- `tts_core/utils.py` with helper functions
- Scripts to test inference (`scripts/run_inference.py`)

---

## 3️⃣ Agent: Text Normalization & BFSI Logic Agent

**Purpose:** Handle domain-specific preprocessing and ensure compliance-ready speech formatting.

**Skills / Responsibilities:**
- Convert numbers, amounts, OTPs, and account numbers to spoken AU English:
- `$1,205` → “twelve hundred and five dollars”  
- `482913` → “four eight two nine one three”
- Expand abbreviations (KYC, IFSC, etc.)
- Handle product terms, regulatory phrases, addresses, suburbs, and location names
- Ensure deterministic output for compliance-sensitive content
- Integrate synthetic data augmentation hooks:
- Interface with OpenVoice2 for accent cloning
- Maintain 60:40 real:synth dataset ratio
- Filter robotic / unnatural outputs
- Metadata management for datasets (`datasets/metadata.csv`)
- Optional QA tests: phoneme coverage, numeric phrase consistency, accent verification

**Output Examples:**
- `text_normalization/number_formatter.py`
- `text_normalization/abbreviation_handler.py`
- `text_normalization/domain_phrases.py`
- Scripts for dataset generation (`scripts/generate_dataset.py`)

---

## Cross-Agent Coordination

- **Project Setup Agent** must run first to create folders and basic files.  
- **Core TTS Agent** can then implement model logic, referencing placeholder folders/files.  
- **Text Normalization Agent** ensures preprocessing rules are available for Core TTS inference and dataset generation.  

**Final Goal:** Each agent contributes modular skills that allow a VS Code Agent to orchestrate building, testing, and fine-tuning a multi-speaker, BFSI-compliant, Australian-accent TTS system locally on Mac M2.

---