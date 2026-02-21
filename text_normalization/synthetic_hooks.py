import hashlib
from typing import List, Dict, Optional


def _deterministic_filename(text: str) -> str:
    h = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"synthetic_{h}.wav"


def augment_synthetic(text_list: List[str], speaker_embedding: Optional[List[float]] = None, target_speaker: Optional[str] = None) -> List[Dict]:
    """Placeholder synthetic augmentation hook.

    This function does not generate audio. Instead it provides the structured
    metadata that a downstream synthesizer or dataset generator would use.

    Returns a list of dicts with keys: `text`, `speaker_id`, `speaker_embedding`, `file_path`, `status`.
    """
    results = []
    for text in text_list:
        file_name = _deterministic_filename(text)
        results.append(
            {
                "text": text,
                "speaker_id": target_speaker or "synthetic",
                "speaker_embedding": speaker_embedding,
                "file_path": file_name,
                "status": "pending_synthesis",
            }
        )
    return results


if __name__ == "__main__":
    demo = augment_synthetic(["This call may be recorded for quality and compliance purposes"], speaker_embedding=[0.1, 0.2])
    print(demo)
