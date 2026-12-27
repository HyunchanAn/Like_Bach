import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v5.evaluator import evaluate_fugue_v6_form  # noqa: E402
from src.v5.fugue_v6_engine import FugueV6Engine  # noqa: E402


def test_fugue_v6_32_measures_full_formal_structure():
    subject = [
        {"pitch": 67, "duration": 1.0, "offset": 0.0, "voice": 1},
        {"pitch": 69, "duration": 1.0, "offset": 1.0, "voice": 1},
        {"pitch": 71, "duration": 1.0, "offset": 2.0, "voice": 1},
        {"pitch": 72, "duration": 1.0, "offset": 3.0, "voice": 1},
        {"pitch": 74, "duration": 1.0, "offset": 4.0, "voice": 1},
        {"pitch": 72, "duration": 1.0, "offset": 5.0, "voice": 1},
        {"pitch": 71, "duration": 1.0, "offset": 6.0, "voice": 1},
        {"pitch": 72, "duration": 1.0, "offset": 7.0, "voice": 1},
    ]
    engine = FugueV6Engine()
    notes, cs1 = engine.generate_fugue(subject, target_measures=32)

    max_end = max(n["offset"] + n["duration"] for n in notes)
    assert max_end / 4.0 == 32.0
    assert len(cs1) >= 4

    form = evaluate_fugue_v6_form(notes, subject, cs1_notes=cs1)
    assert form["exposition_voice_coverage"] == 1.0
    assert form["countersubject_reuse_count"] >= 2
    assert form["stretto_overlap_count"] >= 2
    assert form["dominant_pedal_present"] is True
    assert form["final_cadence_score"] == 1.0
    assert form["asynchronous_onset_ratio"] >= 0.75
