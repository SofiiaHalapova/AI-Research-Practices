"""Smoke tests for protocol parsing, speaker disjointness, unseen attacks, and deterministic padding."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset import (  # noqa: E402
    UtteranceRecord,
    get_seen_and_unseen_attacks,
    pad_or_crop_1d,
    parse_asvspoof2019_protocol,
    verify_no_speaker_overlap,
)


class SmokeTests(unittest.TestCase):
    def test_protocol_parsing_and_unseen_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "proto.txt"
            p.write_text(
                "LA_0001 LA_E_1001 - - bonafide\n"
                "LA_0001 LA_E_1002 - A01 spoof\n"
                "LA_0002 LA_E_1003 - A07 spoof\n",
                encoding="utf-8",
            )
            recs = parse_asvspoof2019_protocol(p)
            self.assertEqual(len(recs), 3)
            self.assertEqual(recs[0].label, 0)
            self.assertEqual(recs[1].label, 1)

            train = [UtteranceRecord("LA_0001", "u1", "A01", 1)]
            dev = [UtteranceRecord("LA_0002", "u2", "A01", 1)]
            eval_r = [UtteranceRecord("LA_0003", "u3", "A07", 1)]
            verify_no_speaker_overlap(train, dev, eval_r)
            seen, unseen = get_seen_and_unseen_attacks(train, eval_r)
            self.assertEqual(seen, {"A01"})
            self.assertEqual(unseen, {"A07"})

    def test_speaker_overlap_raises(self):
        train = [UtteranceRecord("LA_0001", "u1", "A01", 1)]
        dev = [UtteranceRecord("LA_0001", "u2", "A01", 1)]
        eval_r = [UtteranceRecord("LA_0003", "u3", "A07", 1)]
        with self.assertRaises(AssertionError):
            verify_no_speaker_overlap(train, dev, eval_r)

    def test_pad_or_crop_deterministic_and_immutable(self):
        short = [1, 2, 3]
        out = pad_or_crop_1d(short, target_len=8, deterministic=True)
        self.assertEqual(len(out), 8)
        self.assertEqual(short, [1, 2, 3])

        long_sig = list(range(20))
        c1 = pad_or_crop_1d(long_sig, target_len=6, deterministic=True)
        c2 = pad_or_crop_1d(long_sig, target_len=6, deterministic=True)
        self.assertEqual(c1, c2)
        self.assertEqual(len(c1), 6)


if __name__ == "__main__":
    unittest.main()
