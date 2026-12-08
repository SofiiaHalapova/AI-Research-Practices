"""Dataset loading, protocol parsing, and unified audio preprocessing for ASVspoof 2019 LA."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


@dataclass(frozen=True)
class UtteranceRecord:
    speaker_id: str
    utt_id: str
    attack_id: str
    label: int  # 1 = spoof, 0 = bona fide


def parse_asvspoof2019_protocol(
    protocol_path: Path,
    allowed_attacks: Optional[Set[str]] = None,
    excluded_attacks: Optional[Set[str]] = None,
) -> List[UtteranceRecord]:
    """Parse an ASVspoof 2019 LA protocol file without data leakage."""
    records: List[UtteranceRecord] = []
    with open(protocol_path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            speaker_id, utt_id, _, attack_id, key = parts[:5]
            if allowed_attacks is not None and attack_id not in allowed_attacks:
                continue
            if excluded_attacks is not None and attack_id in excluded_attacks:
                continue
            label = 0 if key == "bonafide" else 1
            records.append(
                UtteranceRecord(
                    speaker_id=speaker_id,
                    utt_id=utt_id,
                    attack_id=attack_id,
                    label=label,
                )
            )
    return records


def verify_no_speaker_overlap(
    train_records: List[UtteranceRecord],
    dev_records: List[UtteranceRecord],
    eval_records: List[UtteranceRecord],
) -> None:
    """Ensure train, dev, and eval splits are strictly speaker-disjoint."""
    train_spk = {r.speaker_id for r in train_records}
    dev_spk = {r.speaker_id for r in dev_records}
    eval_spk = {r.speaker_id for r in eval_records}
    assert train_spk.isdisjoint(dev_spk), "Speaker overlap between train and dev"
    assert train_spk.isdisjoint(eval_spk), "Speaker overlap between train and eval"
    assert dev_spk.isdisjoint(eval_spk), "Speaker overlap between dev and eval"


def get_seen_and_unseen_attacks(
    train_records: List[UtteranceRecord],
    eval_records: List[UtteranceRecord],
) -> Tuple[Set[str], Set[str]]:
    """Return seen spoof attack IDs (from train) and unseen spoof attack IDs (in eval)."""
    seen = {r.attack_id for r in train_records if r.label == 1}
    eval_attacks = {r.attack_id for r in eval_records if r.label == 1}
    unseen = eval_attacks - seen
    return seen, unseen


def pad_or_crop_1d(samples, target_len: int, deterministic: bool = True, rng=None):
    """Pad (repeat) or crop a 1D waveform/list to fixed length `target_len`."""
    n = len(samples)
    if n == target_len:
        return samples
    if n < target_len:
        repeats = (target_len // n) + 1
        if isinstance(samples, list):
            return (samples * repeats)[:target_len]
        import numpy as np

        return np.tile(samples, repeats)[:target_len]
    if deterministic:
        start = (n - target_len) // 2
    else:
        start = int(rng.integers(0, n - target_len + 1))
    return samples[start : start + target_len]


def build_asvspoof_datasets(data_root: Path, target_samples: int = 64600):
    """Build PyTorch Dataset objects for train (seen), dev (seen), and eval (unseen)."""
    import numpy as np
    import soundfile as sf
    import torch
    from torch.utils.data import Dataset

    proto_dir = data_root / "ASVspoof2019_LA_cm_protocols"
    train_recs = parse_asvspoof2019_protocol(proto_dir / "ASVspoof2019.LA.cm.train.trn.txt")
    dev_recs = parse_asvspoof2019_protocol(proto_dir / "ASVspoof2019.LA.cm.dev.trl.txt")
    eval_all = parse_asvspoof2019_protocol(proto_dir / "ASVspoof2019.LA.cm.eval.trl.txt")

    verify_no_speaker_overlap(train_recs, dev_recs, eval_all)
    seen_attacks, _ = get_seen_and_unseen_attacks(train_recs, eval_all)
    eval_unseen = [r for r in eval_all if r.label == 0 or r.attack_id not in seen_attacks]

    class ASVspoofLADataset(Dataset):
        def __init__(self, records: List[UtteranceRecord], flac_dir: Path, is_train: bool, seed: int = 42):
            self.records = records
            self.flac_dir = flac_dir
            self.is_train = is_train
            self.rng = np.random.default_rng(seed)

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
            rec = self.records[idx]
            audio_path = self.flac_dir / f"{rec.utt_id}.flac"
            wav, sr = sf.read(audio_path, dtype="float32")
            assert sr == 16000, f"Expected 16000 Hz, got {sr}"
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = pad_or_crop_1d(wav, target_samples, deterministic=not self.is_train, rng=self.rng)
            return torch.from_numpy(wav.copy()), rec.label, rec.attack_id

    return (
        ASVspoofLADataset(train_recs, data_root / "ASVspoof2019_LA_train" / "flac", is_train=True),
        ASVspoofLADataset(dev_recs, data_root / "ASVspoof2019_LA_dev" / "flac", is_train=False),
        ASVspoofLADataset(eval_unseen, data_root / "ASVspoof2019_LA_eval" / "flac", is_train=False),
    )
