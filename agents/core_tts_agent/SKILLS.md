---
description: "Implements acoustic model, vocoder, multi-speaker support, and inference for local TTS"
type: "local"
---

# Core TTS Agent Skills

**Purpose:**  
Implement the main TTS logic: load Coqui TTS models, handle multi-speaker embeddings, vocoder waveform generation, and provide a CLI for inference.

---

## Tasks / Responsibilities

### 1️⃣ Acoustic Model

- Load pretrained Coqui TTS models (e.g., `vctk/vits`)  
- Support multiple speaker embeddings for different agents (male/female, ages)  
- Fine-tune locally on small Australian English datasets  
- Provide `synthesize(text, speaker=None)` function returning waveform  

**Example: `tts_core/acoustic_model.py`**
```python
from TTS.api import TTS

class AcousticModel:
    def __init__(self, model_name="tts_models/en/vctk/vits"):
        self.model = TTS(model_name=model_name, progress_bar=False, gpu=False)

    def synthesize(self, text, speaker=None):
        wav = self.model.tts(text, speaker=speaker)
        return wav

    def save_wav(self, wav, filepath="output.wav"):
        import soundfile as sf
        sf.write(filepath, wav, 22050)
````

---

### 2️⃣ Vocoder

* Convert mel-spectrograms to waveform using HiFiGAN / Multi-Band MelGAN
* Ensure low-latency audio for BFSI call flows

**Example: `tts_core/vocoder.py`**

```python
# Placeholder for vocoder implementation
# For Coqui TTS, often handled internally, can be swapped for HiFiGAN
def vocode(mel_spectrogram):
    # Convert mel to waveform
    pass
```

---

### 3️⃣ Multi-Speaker Support

* Manage unique speaker embeddings per agent
* Switch voices at inference time without retraining core model

**Example: `tts_core/multi_speaker.py`**

```python
# Example placeholder
speaker_embeddings = {
    "professional_male": "speaker_001",
    "friendly_female": "speaker_002",
}
```

---

### 4️⃣ Inference Script

* Provide CLI script to generate speech from arbitrary text

**Example: `scripts/run_inference.py`**

```python
from tts_core.acoustic_model import AcousticModel

if __name__ == "__main__":
    tts = AcousticModel()
    text = "Your account balance is twelve hundred and five dollars"
    wav = tts.synthesize(text, speaker="professional_male")
    tts.save_wav(wav, "sample.wav")
    print("Saved sample.wav")
```

---

### 5️⃣ Hooks for Synthetic Data

* Include placeholders for future OpenVoice2 augmentation
* Ensure real/synthetic flag can be used in datasets

---

### Notes

* All code should be compatible with Mac M2 (PyTorch MPS backend)
* Modular design allows swapping the acoustic model or vocoder in the future
* Keep logging and error handling robust for enterprise-grade TTS

````
