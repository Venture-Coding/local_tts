---
name: "Project Setup Agent"
description: "Bootstrap local_tts project: folder structure, placeholders, requirements, and setup for other agents"
type: "local"
---

# Project Setup Agent Skills

**Purpose:**  
This agent sets up the base project structure for a BFSI-focused, Australian-accent TTS system. It prepares folders, starter files, and placeholders so that other agents (Core TTS Agent, Text Normalization Agent) can populate code.

---

## Tasks / Responsibilities

### 1️⃣ Folder Structure Creation

Create the following folders inside `local_tts`:
local_tts/
├── agents/
│ └── project_setup_agent/
├── tts_core/
├── text_normalization/
├── datasets/
├── scripts/
└── notebooks/


- Inside each Python module folder (`tts_core/`, `text_normalization/`) create `__init__.py` placeholders.
- Inside `datasets/` create subfolders:
  - `datasets/real_au/`
  - `datasets/synthetic_au/`

---

### 2️⃣ Placeholder Files

Create starter files:

- **README.md**  
  Basic project description: 
  ####Local TTS Project
    BFSI-focused, multi-speaker, Australian-accent TTS system.

- **requirements.txt**
```text
torch>=2.1.0
torchaudio>=2.1.0
numpy
pandas
soundfile
coqui-tts
huggingface_hub
librosa
tqdm
num2words
```

- **SKILLS.md placeholders for other agents**

    agents/core_tts_agent/SKILLS.md

    agents/text_normalization_agent/SKILLS.md
    (these will be populated by their respective agents later)

3️⃣ Scripts Folder

Create scripts/ folder with empty placeholder Python files:

run_inference.py → for TTS inference CLI

generate_dataset.py → for synthetic dataset generation

train_model.py → for Coqui fine-tuning

4️⃣ Notebooks Folder

Create notebooks/quick_test.ipynb with:

A placeholder code cell to test TTS output

Example comment: # Load acoustic model here and test sample text output

5️⃣ Metadata / Dataset

Create datasets/metadata.csv with headers:

```file_path,speaker_id,real_or_synth,transcript```

This will be used later for training/fine-tuning.

Leave empty rows initially.