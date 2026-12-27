"""Fugue V6 Formal Counterpoint Engine (32-measure canonical 4-voice architecture).

Sections (for a 2-measure subject in 4/4, scaled cleanly for other subject lengths):
  1. Exposition (m1~8): S -> A (Tonal/Real Answer) -> T -> B, with reusable CS1
  2. Episode 1  (m9~12): Sequential motif modulation (I -> V / i -> III), 2~3 voices
  3. Middle Entry (m13~16): Transposed Subject in V/III + inverted CS1 + free voice
  4. Episode 2  (m17~20): Returning sequential modulation (V/III -> I), 2~3 voices
  5. Stretto    (m21~26): Overlapping Subject entries at +1m offset (B -> T -> A -> S)
  6. Pedal & Cadence (m27~32): Dominant pedal (5) in Bass -> ii6/5 -> V7 -> I
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

NoteDict = Dict[str, Any]

VOICE_RANGES: Dict[int, Tuple[int, int]] = {
    1: (60, 81),  # Soprano: C4 ~ A5
    2: (53, 74),  # Alto:    F3 ~ D5
    3: (46, 67),  # Tenor:   Bb2 ~ G4
    4: (38, 60),  # Bass:    D2 ~ C4
}

MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_NAT_SCALE = (0, 2, 3, 5, 7, 8, 10)
MINOR_HARM_SCALE = (0, 2, 3, 5, 7, 8, 11)


_KEY_NAME_TO_PC: Dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1,
    "D": 2,
    "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6,
    "G": 7,
    "G#": 8, "AB": 8,
    "A": 9,
    "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}


def _parse_key_hint(key_hint: Optional[str]) -> Optional[Tuple[int, bool]]:
    """Parse key hint like 'F', 'Bb', 'Dm', 'F# minor' into (tonic_pc, is_minor)."""
    if not key_hint:
        return None
    raw = str(key_hint).strip()
    if not raw:
        return None
    lower = raw.lower()
    is_minor = "min" in lower or (raw.endswith("m") and len(raw) in (2, 3) and not lower.endswith("maj"))
    base = raw.replace("minor", "").replace("major", "").replace("min", "").replace("maj", "").strip()
    if is_minor and base.endswith("m"):
        base = base[:-1].strip()
    pc = _KEY_NAME_TO_PC.get(base.upper())
    if pc is None:
        return None
    return pc, is_minor


def _infer_key(subject_notes: Sequence[NoteDict], key_hint: Optional[str] = None) -> Tuple[int, bool]:
    """Infer (tonic_pc, is_minor), preferring explicit key_hint from score metadata."""
    parsed = _parse_key_hint(key_hint)
    if parsed is not None:
        return parsed
    if not subject_notes:
        return 0, False
    ordered = sorted(subject_notes, key=lambda n: float(n["offset"]))
    pcs = [int(n["pitch"]) % 12 for n in ordered]
    # Weight opening and closing notes higher (Baroque fugue subjects open on 1 or 5)
    scores: Dict[Tuple[int, bool], float] = {}
    for tonic in range(12):
        maj_set = {(tonic + s) % 12 for s in MAJOR_SCALE}
        min_set = {(tonic + s) % 12 for s in MINOR_HARM_SCALE} | {(tonic + s) % 12 for s in MINOR_NAT_SCALE}
        for is_min, tmpl in ((False, maj_set), (True, min_set)):
            sc = sum(1.0 for pc in pcs if pc in tmpl)
            if pcs[0] == tonic:
                sc += 2.2
            elif pcs[0] == (tonic + 7) % 12:
                sc += 1.0
            if pcs[-1] == tonic:
                sc += 1.8
            elif pcs[-1] == (tonic + 7) % 12:
                sc += 0.6
            if (tonic + (3 if is_min else 4)) % 12 in pcs:
                sc += 1.2
            scores[(tonic, is_min)] = sc
    return max(scores, key=lambda k: scores[k])


def _scale_pcs(tonic_pc: int, is_minor: bool) -> List[int]:
    tmpl = MINOR_HARM_SCALE if is_minor else MAJOR_SCALE
    return [(tonic_pc + s) % 12 for s in tmpl]


def _diatonic_step(pitch: int, steps: int, scale: Sequence[int]) -> int:
    """Shift MIDI pitch by diatonic scale steps, clamping to nearest valid scale tone."""
    cur_pc = pitch % 12
    # Snap to nearest pitch in scale first
    if cur_pc not in scale:
        pitch = min(range(pitch - 1, pitch + 2), key=lambda p: (0 if (p % 12) in scale else 1, abs(p - pitch)))
        cur_pc = pitch % 12
    idx = list(scale).index(cur_pc)
    octave = pitch // 12
    new_idx = idx + steps
    while new_idx >= len(scale):
        new_idx -= len(scale)
        octave += 1
    while new_idx < 0:
        new_idx += len(scale)
        octave -= 1
    return octave * 12 + scale[new_idx]


def _snap_to_range(pitch: int, voice: int) -> int:
    lo, hi = VOICE_RANGES[voice]
    while pitch < lo:
        pitch += 12
    while pitch > hi:
        pitch -= 12
    return max(lo, min(hi, pitch))


def _active_pitches_at(notes: Sequence[NoteDict], t: float, exclude_voice: Optional[int] = None) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for n in notes:
        v = int(n["voice"])
        if exclude_voice is not None and v == exclude_voice:
            continue
        off = float(n["offset"])
        dur = float(n["duration"])
        if off - 0.005 <= t < off + dur - 0.005:
            out.append((v, int(n["pitch"])))
    return out


def _is_consonant(p1: int, p2: int, strict: bool = True) -> bool:
    iv = abs(p1 - p2) % 12
    if strict:
        return iv in (0, 3, 4, 7, 8, 9)
    # Weak beat allows P4/M2/m7 passing dissonance, still forbids harsh m2/M7
    return iv not in (1, 11)


def _transpose_subject(
    subject_notes: Sequence[NoteDict],
    start_offset: float,
    semitones: int,
    voice: int,
    tonic_pc: int,
    tonal_answer: bool = False,
    snap_scale: Optional[Sequence[int]] = None,
) -> List[NoteDict]:
    """Place a transposed Subject or Tonal Answer starting at start_offset."""
    if not subject_notes:
        return []
    ordered = sorted(subject_notes, key=lambda n: float(n["offset"]))
    min_off = float(ordered[0]["offset"])
    # Check octave shift that best fits target voice center
    lo, hi = VOICE_RANGES[voice]
    center = (lo + hi) * 0.5
    raw_mean = sum(int(n["pitch"]) + semitones for n in ordered) / len(ordered)
    oct_shift = 0
    while raw_mean + oct_shift < center - 7 and max(int(n["pitch"]) + semitones + oct_shift for n in ordered) + 12 <= hi:
        oct_shift += 12
    while raw_mean + oct_shift > center + 7 and min(int(n["pitch"]) + semitones + oct_shift for n in ordered) - 12 >= lo:
        oct_shift -= 12

    out: List[NoteDict] = []
    dom_pc = (tonic_pc + 7) % 12
    for idx, n in enumerate(ordered):
        p = int(n["pitch"]) + semitones + oct_shift
        # Authentic Baroque Tonal Answer: opening dominant (5) answers as tonic (1)
        if tonal_answer and idx == 0 and (int(n["pitch"]) % 12) == dom_pc:
            p -= 2
        # Optional diatonic snap (used for invertible CS1 reuse to avoid spurious accidentals)
        if snap_scale and (p % 12) not in snap_scale:
            p = min(range(p - 1, p + 2), key=lambda cand: (0 if (cand % 12) in snap_scale else 1, abs(cand - p)))
        # Clamp strictly into voice range by octave
        p = _snap_to_range(p, voice)
        out.append(
            {
                "pitch": p,
                "duration": round(float(n["duration"]), 4),
                "offset": round(start_offset + float(n["offset"]) - min_off, 4),
                "voice": voice,
            }
        )
    return out


_STD_DURS = (0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)


class NeuralPriorV53:
    """Lightweight GPU/CPU wrapper around V5.3 UnifiedTransformerV5 for pitch prior scoring."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        vocab_path: Optional[str] = None,
    ) -> None:
        self.available = False
        self.model = None
        self.device = "cpu"
        self.stoi: Dict[str, int] = {}
        self.pitch_token_ids: Dict[int, int] = {}
        self._dur_tokens: Dict[float, int] = {}
        self._cache: Dict[Tuple[int, ...], Dict[int, float]] = {}

        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        v_path = vocab_path or os.path.join(root, "data", "processed", "v5", "fugue_vocab_v5.pkl")
        st_path = os.path.join(root, "data", "processed", "v5", "fugue_model_v5.safetensors")
        pt_path = model_path or os.path.join(root, "data", "processed", "v5", "fugue_model_v5.pt")
        if not os.path.exists(v_path) or (not os.path.exists(st_path) and not os.path.exists(pt_path)):
            return

        try:
            import pickle
            import torch
            from src.v5.models import BachTransformerConfig, UnifiedTransformerV5

            with open(v_path, "rb") as f:
                vocab = pickle.load(f)
            self.stoi = vocab["stoi"] if isinstance(vocab, dict) else dict(vocab.stoi)
            vocab_size = len(self.stoi)

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            cfg = BachTransformerConfig(
                model_scale="small",
                block_size=4096,
                dropout=0.0,
                is_causal=True,
                ignore_index=self.stoi.get("[PAD]", 0),
            )
            model = UnifiedTransformerV5(vocab_size=vocab_size, device=self.device, config=cfg)
            if os.path.exists(st_path):
                from safetensors.torch import load_file
                sd = load_file(st_path, device=self.device)
            else:
                sd = torch.load(pt_path, map_location=self.device, weights_only=False)
                if isinstance(sd, dict) and "model_state_dict" in sd:
                    sd = sd["model_state_dict"]
            model.load_state_dict(sd, strict=True)
            model.to(self.device)
            model.eval()
            self.model = model

            for p in range(24, 97):
                tok = f"P{p}"
                if tok in self.stoi:
                    self.pitch_token_ids[p] = self.stoi[tok]
            for d in _STD_DURS:
                tok = f"D{d}"
                if tok in self.stoi:
                    self._dur_tokens[d] = self.stoi[tok]
            self.available = True
        except Exception:
            self.available = False

    def _encode_context(self, existing_notes: Sequence[NoteDict], t: float, voice: int) -> List[int]:
        recent = [n for n in existing_notes if float(n["offset"]) <= t + 0.005]
        recent.sort(key=lambda n: (float(n["offset"]), int(n["voice"])))
        recent = recent[-42:]

        ids: List[int] = []
        last_bar = -1
        for n in recent:
            bar_idx = int(float(n["offset"]) // 4.0) + 1
            if bar_idx != last_bar:
                b_tok = f"[BAR_{min(128, max(1, bar_idx))}]"
                if b_tok in self.stoi:
                    ids.append(self.stoi[b_tok])
                last_bar = bar_idx
            v_tok = f"[VOICE_{int(n['voice'])}]"
            if v_tok in self.stoi:
                ids.append(self.stoi[v_tok])
            p_id = self.pitch_token_ids.get(int(n["pitch"]))
            if p_id is not None:
                ids.append(p_id)
            dur = float(n["duration"])
            nearest_d = min(_STD_DURS, key=lambda x: abs(x - dur))
            if nearest_d in self._dur_tokens:
                ids.append(self._dur_tokens[nearest_d])

        v_tok = f"[VOICE_{voice}]"
        if v_tok in self.stoi:
            ids.append(self.stoi[v_tok])
        return ids[-256:] if ids else [self.stoi.get("[VOICE_1]", 0)]

    def pitch_log_probs(
        self,
        existing_notes: Sequence[NoteDict],
        t: float,
        voice: int,
    ) -> Dict[int, float]:
        if not self.available or self.model is None:
            return {}
        ctx = self._encode_context(existing_notes, t, voice)
        key = tuple(ctx[-48:])
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        import torch

        x = torch.tensor([ctx], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits, _ = self.model(x)
            last_logits = logits[0, -1]
            # Normalize log-probabilities strictly over valid pitch tokens
            p_list = sorted(self.pitch_token_ids.items())
            ids_t = torch.tensor([tid for _, tid in p_list], dtype=torch.long, device=self.device)
            p_logits = last_logits.index_select(0, ids_t).float()
            p_logp = torch.log_softmax(p_logits, dim=0)
            p_centered = (p_logp - p_logp.mean()).cpu().tolist()

        out = {pitch: max(-6.0, min(6.0, float(val))) for (pitch, _), val in zip(p_list, p_centered)}
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[key] = out
        return out


def _choose_counterpoint_pitch(
    t: float,
    dur: float,
    voice: int,
    prev_pitch: Optional[int],
    existing_notes: Sequence[NoteDict],
    scale: Sequence[int],
    strong_beat: bool,
    prefer_degree_pc: Optional[int] = None,
    previous_slice_map: Optional[Dict[int, int]] = None,
    rng_seed_idx: int = 0,
    neural_prior: Optional[Dict[int, float]] = None,
    neural_prior_weight: float = 0.0,
    recent_pitches: Optional[Sequence[int]] = None,
) -> Optional[int]:
    """Select the most musical, consonant, independent counterpoint pitch at time t."""
    lo, hi = VOICE_RANGES[voice]
    active = _active_pitches_at(existing_notes, t, exclude_voice=voice)
    active_mid = _active_pitches_at(existing_notes, t + dur * 0.5, exclude_voice=voice)

    # Enforce voice ordering bounds strictly
    upper_bound = hi
    lower_bound = lo
    for ov, op in active:
        if ov < voice:
            upper_bound = min(upper_bound, op - 1)
        elif ov > voice:
            lower_bound = max(lower_bound, op + 1)
    if lower_bound > upper_bound:
        lower_bound, upper_bound = lo, hi

    best_score = -1e9
    best_p: Optional[int] = None
    scale_set = set(scale)

    for p in range(lower_bound, upper_bound + 1):
        if p % 12 not in scale_set:
            continue
        score = 0.0

        # 1. Harmonic consonance against all active voices (highest priority!)
        harsh = False
        for _ov, op in active:
            iv = abs(p - op) % 12
            if iv in (1, 11):
                harsh = True
                score -= 120.0 if strong_beat else 55.0
            elif iv == 6:
                score -= 35.0 if strong_beat else 10.0
            elif iv in (3, 4, 8, 9):
                score += 18.0  # Rich imperfect consonances (3rds & 6ths)
            elif iv == 7:
                score += 10.0
            elif iv == 0:
                score += 4.0 if abs(p - op) >= 12 else -15.0  # Avoid unison collision
            else:  # 2, 10, 5
                score -= 12.0 if strong_beat else 1.0

        # Check midpoint clash too
        for _ov, op in active_mid:
            if abs(p - op) % 12 in (1, 11):
                score -= 30.0

        # 2. Melodic smoothness, contrary motion & leap control
        if prev_pitch is not None:
            mel_iv = abs(p - prev_pitch)
            if mel_iv == 0:
                score -= 8.0
            elif mel_iv in (1, 2):
                score += 12.0  # Stepwise motion preferred
            elif mel_iv in (3, 4):
                score += 8.0
            elif mel_iv in (5, 7):
                score += 3.0
            elif mel_iv == 6:
                score -= 22.0
            elif mel_iv > 9:
                score -= 20.0
            elif mel_iv > 12:
                score -= 45.0

            # Reward contrary motion & penalize parallel 5ths/8ths
            if previous_slice_map:
                for ov, op_curr in active:
                    op_prev = previous_slice_map.get(ov)
                    pv_prev = previous_slice_map.get(voice)
                    if op_prev is None or pv_prev is None:
                        continue
                    dp_v = p - pv_prev
                    dp_o = op_curr - op_prev
                    if dp_v * dp_o < 0:
                        score += 6.0  # Contrary motion!
                    if dp_v != 0 and dp_o != 0:
                        iv_prev = abs(pv_prev - op_prev) % 12
                        iv_curr = abs(p - op_curr) % 12
                        if iv_prev in (0, 7) and iv_curr == iv_prev:
                            score -= 40.0

        # 3. Prefer chord root/3rd/5th or target harmonic tone
        if prefer_degree_pc is not None and (p % 12) == prefer_degree_pc:
            score += 9.0

        # 4. Keep inner voices comfortably spaced (S-A <= 12, A-T <= 12)
        for ov, op in active:
            if abs(ov - voice) == 1 and voice in (2, 3):
                if abs(p - op) > 12:
                    score -= 10.0

        # 5. Anti-oscillation guard: strongly discourage A-B-A pendulum loops and stuck notes
        if recent_pitches:
            if len(recent_pitches) >= 2 and p == recent_pitches[-2]:
                score -= 22.0
            if len(recent_pitches) >= 3 and p == recent_pitches[-3]:
                score -= 12.0
            if recent_pitches[-6:].count(p) >= 2:
                score -= 14.0

        # 6. Optional V5.3 neural logit prior bonus (centered log-probability)
        if neural_prior and neural_prior_weight > 0.0:
            score += neural_prior_weight * neural_prior.get(p, 0.0)

        # 7. Gentle deterministic tie-breaker for melodic variety
        score += 0.3 * (((p * 7 + rng_seed_idx * 13) % 11) - 5)

        # Hard skip harsh strong-beat dissonance if better exists
        if harsh and strong_beat:
            score -= 40.0

        if score > best_score:
            best_score = score
            best_p = p

    return best_p


def _complementary_durations(
    active_notes: Sequence[NoteDict],
    t: float,
    remaining_in_bar: float,
    bar_idx: int = 0,
    voice: int = 1,
) -> List[float]:
    """Choose complementary Baroque rhythm durations, varied across bars to avoid loops."""
    durs_at_t = [float(n["duration"]) for n in active_notes]
    rot = (bar_idx + voice) % 3
    if not durs_at_t:
        pools = [
            [1.0, 0.5, 0.5, 1.0, 1.0],
            [0.5, 0.5, 1.0, 1.0, 1.0],
            [1.5, 0.5, 1.0, 1.0],
        ]
    else:
        min_d = min(durs_at_t)
        if min_d <= 0.5:
            pools = [
                [1.0, 2.0, 1.0],
                [2.0, 1.0, 1.0],
                [1.0, 1.0, 0.5, 0.5, 1.0],
            ]
        elif min_d >= 1.5:
            pools = [
                [0.5, 0.5, 1.0, 0.5, 0.5, 1.0],
                [1.0, 0.5, 0.5, 0.5, 0.5, 1.0],
                [0.5, 0.5, 0.5, 0.5, 1.0, 1.0],
            ]
        else:
            pools = [
                [0.5, 0.5, 1.0, 1.0, 1.0],
                [1.0, 0.5, 0.5, 1.0, 1.0],
                [1.0, 1.0, 0.5, 0.5, 1.0],
            ]
    cands = pools[rot]
    out: List[float] = []
    acc = 0.0
    for d in cands:
        if acc >= remaining_in_bar - 0.01:
            break
        step = min(d, remaining_in_bar - acc)
        if step >= 0.25:
            out.append(round(step, 4))
            acc += step
    if acc < remaining_in_bar - 0.01:
        out.append(round(remaining_in_bar - acc, 4))
    return out


class FugueV6Engine:
    """Formal 32-measure 4-voice Baroque Fugue generator (Rule-Skeleton + optional V5.3 neural prior)."""

    def __init__(
        self,
        use_neural_prior: bool = False,
        neural_prior_weight: float = 2.0,
        neural_prior: Optional[NeuralPriorV53] = None,
    ) -> None:
        self.use_neural_prior = use_neural_prior
        self.neural_prior_weight = float(neural_prior_weight)
        if neural_prior is not None:
            self.neural_prior = neural_prior
        elif use_neural_prior:
            self.neural_prior = NeuralPriorV53()
        else:
            self.neural_prior = None

    def _generate_counterpoint_line(
        self,
        voice: int,
        start_offset: float,
        end_offset: float,
        existing_notes: Sequence[NoteDict],
        scale: Sequence[int],
        beats_per_bar: float = 4.0,
        prev_pitch: Optional[int] = None,
        prefer_pcs: Optional[Sequence[int]] = None,
        allow_breathing_rest: bool = False,
        seed_offset: int = 0,
    ) -> List[NoteDict]:
        line: List[NoteDict] = []
        t = start_offset
        step_idx = seed_offset
        cur_prev = prev_pitch
        prev_slice_map: Dict[int, int] = {}
        recent_pitches: List[int] = [int(prev_pitch)] if prev_pitch is not None else []

        while t < end_offset - 0.01:
            bar_idx = int(t // beats_per_bar)
            bar_pos = t % beats_per_bar
            rem_in_bar = min(beats_per_bar - bar_pos, end_offset - t)
            active_now = _active_pitches_at(existing_notes, t, exclude_voice=voice)
            active_objs = [n for n in existing_notes if float(n["offset"]) - 0.005 <= t < float(n["offset"]) + float(n["duration"]) - 0.005 and int(n["voice"]) != voice]

            # Occasional breathing rest at bar start if >= 2 other voices are already active
            if allow_breathing_rest and bar_pos < 0.01 and len(active_now) >= 2 and (step_idx % 3 == 1):
                rest_len = min(1.0, rem_in_bar)
                t += rest_len
                step_idx += 1
                continue

            durs = _complementary_durations(active_objs, t, rem_in_bar, bar_idx=bar_idx, voice=voice)
            for d in durs:
                if t >= end_offset - 0.01:
                    break
                strong_beat = (t % 2.0) < 0.05
                pref_pc = prefer_pcs[step_idx % len(prefer_pcs)] if prefer_pcs else None
                prior_map = None
                if self.use_neural_prior and self.neural_prior is not None and self.neural_prior.available:
                    prior_map = self.neural_prior.pitch_log_probs(existing_notes, t, voice)
                p = _choose_counterpoint_pitch(
                    t=t,
                    dur=d,
                    voice=voice,
                    prev_pitch=cur_prev,
                    existing_notes=existing_notes,
                    scale=scale,
                    strong_beat=strong_beat,
                    prefer_degree_pc=pref_pc,
                    previous_slice_map=prev_slice_map,
                    rng_seed_idx=step_idx + bar_idx * 7,
                    neural_prior=prior_map,
                    neural_prior_weight=self.neural_prior_weight,
                    recent_pitches=recent_pitches,
                )
                if p is not None:
                    line.append({"pitch": p, "duration": round(d, 4), "offset": round(t, 4), "voice": voice})
                    cur_prev = p
                    recent_pitches.append(p)
                    if len(recent_pitches) > 12:
                        recent_pitches = recent_pitches[-12:]
                    prev_slice_map = {ov: op for ov, op in _active_pitches_at(existing_notes, t, exclude_voice=voice)}
                    prev_slice_map[voice] = p
                t += d
                step_idx += 1
        return line

    def _extract_motif(self, subject_notes: Sequence[NoteDict], beats_per_bar: float = 4.0) -> List[NoteDict]:
        """Extract the head 1-measure rhythmic-melodic motif from the Subject for Episodes."""
        ordered = sorted(subject_notes, key=lambda n: float(n["offset"]))
        min_off = float(ordered[0]["offset"])
        motif: List[NoteDict] = []
        for n in ordered:
            rel_off = float(n["offset"]) - min_off
            if rel_off >= beats_per_bar - 0.01:
                break
            dur = min(float(n["duration"]), beats_per_bar - rel_off)
            if dur >= 0.25:
                motif.append(
                    {
                        "pitch": int(n["pitch"]),
                        "duration": round(dur, 4),
                        "offset": round(rel_off, 4),
                        "voice": 1,
                    }
                )
        return motif if motif else [dict(ordered[0], offset=0.0, duration=1.0)]

    def _place_diatonic_motif(
        self,
        motif: Sequence[NoteDict],
        start_offset: float,
        diatonic_steps: int,
        voice: int,
        scale: Sequence[int],
        invert: bool = False,
    ) -> List[NoteDict]:
        if not motif:
            return []
        pivot = int(motif[0]["pitch"])
        out: List[NoteDict] = []
        for n in motif:
            raw_p = int(n["pitch"])
            if invert:
                raw_p = pivot - (raw_p - pivot)
            shifted = _diatonic_step(raw_p, diatonic_steps, scale)
            out.append(
                {
                    "pitch": _snap_to_range(shifted, voice),
                    "duration": round(float(n["duration"]), 4),
                    "offset": round(start_offset + float(n["offset"]), 4),
                    "voice": voice,
                }
            )
        return out

    def _build_final_cadence(
        self,
        bar_start: float,
        tonic_pc: int,
        is_minor: bool,
        beats_per_bar: float = 4.0,
    ) -> List[NoteDict]:
        """Build a clean, zero-parallel authentic V -> I cadence (bar_start: V on b0..2, I on b2..4)."""
        dom_pc = (tonic_pc + 7) % 12
        half = beats_per_bar * 0.5

        def _nearest(pc: int, lo: int, hi: int, target: int) -> int:
            cands = [p for p in range(lo, hi + 1) if p % 12 == pc]
            return min(cands, key=lambda p: abs(p - target)) if cands else target

        # Bass: 5 -> 1
        b_dom = _nearest(dom_pc, 40, 50, 43)
        b_ton = _nearest(tonic_pc, 38, 55, b_dom + 5 if b_dom + 5 <= 55 else b_dom - 7)
        if (b_ton - b_dom) % 12 != 5:
            b_ton = _nearest(tonic_pc, 38, 58, b_dom + 5)

        # Tenor: oblique common tone 5 -> 5
        t_dom = _nearest(dom_pc, 50, 62, 55)
        t_ton = t_dom

        # Alto: stepwise 2 -> 3
        a_dom = _nearest((tonic_pc + 2) % 12, 57, 68, 62)
        a_ton = a_dom + (1 if is_minor else 2)

        # Soprano: leading tone 7 -> 1
        s_ton = _nearest(tonic_pc, 66, 79, 72)
        s_dom = s_ton - 1

        # Ensure strict S > A > T > B ordering on both chords
        while a_dom >= s_dom:
            s_dom += 12
            s_ton += 12
        while t_dom >= a_dom:
            t_dom -= 12
            t_ton -= 12
        while b_dom >= t_dom:
            b_dom -= 12
            b_ton -= 12

        return [
            {"pitch": s_dom, "duration": half, "offset": bar_start, "voice": 1},
            {"pitch": s_ton, "duration": half, "offset": bar_start + half, "voice": 1},
            {"pitch": a_dom, "duration": half, "offset": bar_start, "voice": 2},
            {"pitch": a_ton, "duration": half, "offset": bar_start + half, "voice": 2},
            {"pitch": t_dom, "duration": half, "offset": bar_start, "voice": 3},
            {"pitch": t_ton, "duration": half, "offset": bar_start + half, "voice": 3},
            {"pitch": b_dom, "duration": half, "offset": bar_start, "voice": 4},
            {"pitch": b_ton, "duration": half, "offset": bar_start + half, "voice": 4},
        ]

    def generate_fugue(
        self,
        subject_notes: Sequence[NoteDict],
        target_measures: int = 32,
        beats_per_bar: float = 4.0,
        tonal_answer: bool = True,
        key_hint: Optional[str] = None,
    ) -> Tuple[List[NoteDict], List[NoteDict]]:
        """Generate a complete formal 4-voice fugue.

        Returns (all_notes, cs1_template_notes).
        """
        if not subject_notes:
            return [], []

        tonic_pc, is_minor = _infer_key(subject_notes, key_hint=key_hint)
        scale_i = _scale_pcs(tonic_pc, is_minor)
        dom_pc = (tonic_pc + 7) % 12
        rel_pc = (tonic_pc + 3) % 12 if is_minor else (tonic_pc + 9) % 12
        scale_mid = _scale_pcs(rel_pc, not is_minor) if is_minor else _scale_pcs(dom_pc, False)

        subj_sorted = sorted(subject_notes, key=lambda n: float(n["offset"]))
        subj_end = max(float(n["offset"]) + float(n["duration"]) for n in subj_sorted)
        subj_m = max(1, int((subj_end + beats_per_bar - 0.05) // beats_per_bar))
        subj_len_beats = float(subj_m) * beats_per_bar

        # Canonical minimum 32 measures for 2-bar subject (scales cleanly if subject differs)
        exp_m = 4 * subj_m  # 8
        ep1_m = 2 * subj_m  # 4
        mid_m = 2 * subj_m  # 4
        ep2_m = 2 * subj_m  # 4
        str_m = 3 * subj_m  # 6
        cad_m = max(4, target_measures - (exp_m + ep1_m + mid_m + ep2_m + str_m))  # 6 -> total 32

        all_notes: List[NoteDict] = []

        # ------------------------------------------------------------------
        # 1. EXPOSITION (m1 .. m8): S -> A -> T -> B with reusable CS1
        # ------------------------------------------------------------------
        # m1~2: Voice 1 Subject (solo)
        v1_subj = _transpose_subject(subj_sorted, 0.0, 0, voice=1, tonic_pc=tonic_pc, tonal_answer=False)
        all_notes.extend(v1_subj)

        # m3~4: Voice 2 Answer (V) + Voice 1 Countersubject (CS1)
        ans_start = subj_len_beats
        v2_ans = _transpose_subject(subj_sorted, ans_start, -5, voice=2, tonic_pc=tonic_pc, tonal_answer=tonal_answer, snap_scale=scale_mid)
        all_notes.extend(v2_ans)
        cs1_notes = self._generate_counterpoint_line(
            voice=1,
            start_offset=ans_start,
            end_offset=ans_start + subj_len_beats,
            existing_notes=v2_ans,
            scale=scale_i,
            beats_per_bar=beats_per_bar,
            prev_pitch=v1_subj[-1]["pitch"],
            prefer_pcs=[(dom_pc + 4) % 12, dom_pc, (tonic_pc + 4 if not is_minor else tonic_pc + 3) % 12],
            seed_offset=1,
        )
        all_notes.extend(cs1_notes)

        # Normalize CS1 template relative to offset=0 for exact invertible reuse
        cs1_template = [
            {
                "pitch": int(n["pitch"]),
                "duration": float(n["duration"]),
                "offset": round(float(n["offset"]) - ans_start, 4),
                "voice": 1,
            }
            for n in cs1_notes
        ]

        # m5~6: Voice 3 Subject (I) + Voice 2 CS1 (transposed -7 / invertible) + Voice 1 free counterpoint
        t_start = 2.0 * subj_len_beats
        v3_subj = _transpose_subject(subj_sorted, t_start, -12, voice=3, tonic_pc=tonic_pc, tonal_answer=False)
        all_notes.extend(v3_subj)
        v2_cs = _transpose_subject(cs1_template, t_start, -7, voice=2, tonic_pc=tonic_pc, tonal_answer=False, snap_scale=scale_i)
        all_notes.extend(v2_cs)
        v1_free1 = self._generate_counterpoint_line(
            voice=1,
            start_offset=t_start,
            end_offset=t_start + subj_len_beats,
            existing_notes=all_notes,
            scale=scale_i,
            beats_per_bar=beats_per_bar,
            prev_pitch=cs1_notes[-1]["pitch"] if cs1_notes else v1_subj[-1]["pitch"],
            allow_breathing_rest=True,
            seed_offset=5,
        )
        all_notes.extend(v1_free1)

        # m7~8: Voice 4 Answer (V) + Voice 3 CS1 (transposed -12) + Voice 1 & 2 free
        b_start = 3.0 * subj_len_beats
        v4_ans = _transpose_subject(subj_sorted, b_start, -17, voice=4, tonic_pc=tonic_pc, tonal_answer=tonal_answer, snap_scale=scale_mid)
        all_notes.extend(v4_ans)
        v3_cs = _transpose_subject(cs1_template, b_start, -12, voice=3, tonic_pc=tonic_pc, tonal_answer=False, snap_scale=scale_i)
        all_notes.extend(v3_cs)
        v2_free1 = self._generate_counterpoint_line(
            voice=2,
            start_offset=b_start,
            end_offset=b_start + subj_len_beats,
            existing_notes=all_notes,
            scale=scale_i,
            beats_per_bar=beats_per_bar,
            prev_pitch=v2_cs[-1]["pitch"] if v2_cs else None,
            allow_breathing_rest=True,
            seed_offset=9,
        )
        all_notes.extend(v2_free1)
        v1_free2 = self._generate_counterpoint_line(
            voice=1,
            start_offset=b_start,
            end_offset=b_start + subj_len_beats,
            existing_notes=all_notes,
            scale=scale_i,
            beats_per_bar=beats_per_bar,
            prev_pitch=v1_free1[-1]["pitch"] if v1_free1 else None,
            allow_breathing_rest=True,
            seed_offset=13,
        )
        all_notes.extend(v1_free2)

        # ------------------------------------------------------------------
        # 2. EPISODE 1 (m9 .. m12): Sequential motif modulation (I -> V/III)
        #    Lighter 2~3 voice texture with clear descending-2nd sequence!
        # ------------------------------------------------------------------
        ep1_start = float(exp_m) * beats_per_bar
        motif = self._extract_motif(subj_sorted, beats_per_bar)
        seq_steps = [0, -1, -2, -3]  # Clear Baroque descending sequence
        for k in range(ep1_m):
            bar_off = ep1_start + k * beats_per_bar
            seq_s = seq_steps[k % len(seq_steps)]
            # Alternate imitative motif between S (k even) and A (k odd)
            lead_v = 1 if (k % 2 == 0) else 2
            lead_motif = self._place_diatonic_motif(motif, bar_off, seq_s, lead_v, scale_i, invert=False)
            all_notes.extend(lead_motif)
            # Partner voice in Bass (light 2-voice or 3-voice episode texture)
            bass_line = self._generate_counterpoint_line(
                voice=4,
                start_offset=bar_off,
                end_offset=bar_off + beats_per_bar,
                existing_notes=all_notes,
                scale=scale_i if k < 2 else scale_mid,
                beats_per_bar=beats_per_bar,
                seed_offset=20 + k * 3,
            )
            all_notes.extend(bass_line)
            if k >= 2:
                inner_v = 3
                inner_line = self._generate_counterpoint_line(
                    voice=inner_v,
                    start_offset=bar_off,
                    end_offset=bar_off + beats_per_bar,
                    existing_notes=all_notes,
                    scale=scale_mid,
                    beats_per_bar=beats_per_bar,
                    allow_breathing_rest=True,
                    seed_offset=30 + k * 3,
                )
                all_notes.extend(inner_line)

        # ------------------------------------------------------------------
        # 3. MIDDLE ENTRY (m13 .. m16): Modulated Subject + CS1 reuse
        # ------------------------------------------------------------------
        mid_start = float(exp_m + ep1_m) * beats_per_bar
        mid_semi = 3 if is_minor else 7  # Relative major (III) or Dominant (V)
        v4_mid = _transpose_subject(subj_sorted, mid_start, mid_semi - 24, voice=4, tonic_pc=tonic_pc, tonal_answer=False)
        all_notes.extend(v4_mid)
        v1_mid_cs = _transpose_subject(cs1_template, mid_start, mid_semi, voice=1, tonic_pc=tonic_pc, tonal_answer=False, snap_scale=scale_mid)
        all_notes.extend(v1_mid_cs)
        v2_mid_free = self._generate_counterpoint_line(
            voice=2,
            start_offset=mid_start,
            end_offset=mid_start + subj_len_beats,
            existing_notes=all_notes,
            scale=scale_mid,
            beats_per_bar=beats_per_bar,
            allow_breathing_rest=True,
            seed_offset=41,
        )
        all_notes.extend(v2_mid_free)

        # Second half of Middle Entry (m15~16): Tenor re-statement + Alto CS1
        mid2_start = mid_start + subj_len_beats
        v3_mid2 = _transpose_subject(subj_sorted, mid2_start, mid_semi - 12, voice=3, tonic_pc=tonic_pc, tonal_answer=False)
        all_notes.extend(v3_mid2)
        v2_mid2_cs = _transpose_subject(cs1_template, mid2_start, mid_semi - 5, voice=2, tonic_pc=tonic_pc, tonal_answer=False, snap_scale=scale_mid)
        all_notes.extend(v2_mid2_cs)
        v4_mid2_free = self._generate_counterpoint_line(
            voice=4,
            start_offset=mid2_start,
            end_offset=mid2_start + subj_len_beats,
            existing_notes=all_notes,
            scale=scale_mid,
            beats_per_bar=beats_per_bar,
            allow_breathing_rest=False,
            seed_offset=49,
        )
        all_notes.extend(v4_mid2_free)

        # ------------------------------------------------------------------
        # 4. EPISODE 2 (m17 .. m20): Inverted motif sequence returning to I
        # ------------------------------------------------------------------
        ep2_start = float(exp_m + ep1_m + mid_m) * beats_per_bar
        ep2_steps = [2, 1, 0, -1]
        for k in range(ep2_m):
            bar_off = ep2_start + k * beats_per_bar
            seq_s = ep2_steps[k % len(ep2_steps)]
            lead_v = 2 if (k % 2 == 0) else 1
            lead_m = self._place_diatonic_motif(motif, bar_off, seq_s, lead_v, scale_i, invert=True)
            all_notes.extend(lead_m)
            other_v = 3 if lead_v == 1 else 4
            other_line = self._generate_counterpoint_line(
                voice=other_v,
                start_offset=bar_off,
                end_offset=bar_off + beats_per_bar,
                existing_notes=all_notes,
                scale=scale_i,
                beats_per_bar=beats_per_bar,
                seed_offset=60 + k * 5,
            )
            all_notes.extend(other_line)
            if k >= 1:
                sup_v = 4 if other_v == 3 else 3
                sup_line = self._generate_counterpoint_line(
                    voice=sup_v,
                    start_offset=bar_off,
                    end_offset=bar_off + beats_per_bar,
                    existing_notes=all_notes,
                    scale=scale_i,
                    beats_per_bar=beats_per_bar,
                    allow_breathing_rest=True,
                    seed_offset=70 + k * 5,
                )
                all_notes.extend(sup_line)

        # ------------------------------------------------------------------
        # 5. STRETTO (m21 .. m26): Overlapping Subject entries (+1m offset!)
        # ------------------------------------------------------------------
        str_start = float(exp_m + ep1_m + mid_m + ep2_m) * beats_per_bar
        stretto_plan = [
            (4, 0.0, -24),          # m21: Bass enters
            (3, beats_per_bar, -12),     # m22: Tenor overlaps 1m later!
            (2, 2.0 * beats_per_bar, -5),  # m23: Alto overlaps 1m later!
            (1, 3.0 * beats_per_bar, 0),   # m24: Soprano overlaps 1m later!
        ]
        for v_id, rel_off, semi in stretto_plan:
            entry = _transpose_subject(
                subj_sorted,
                str_start + rel_off,
                semi,
                voice=v_id,
                tonic_pc=tonic_pc,
                tonal_answer=(v_id in (2,)),
            )
            # Nudge only strong-beat harsh m2/M7 notes inside overlapping entries by diatonic step
            for n in entry:
                t_n = float(n["offset"])
                active_other = _active_pitches_at(all_notes, t_n, exclude_voice=v_id)
                if any(abs(n["pitch"] - op) % 12 in (1, 11) for _ov, op in active_other):
                    alt = _choose_counterpoint_pitch(
                        t=t_n,
                        dur=float(n["duration"]),
                        voice=v_id,
                        prev_pitch=n["pitch"],
                        existing_notes=all_notes,
                        scale=scale_i,
                        strong_beat=True,
                        prefer_degree_pc=n["pitch"] % 12,
                        rng_seed_idx=80,
                    )
                    if alt is not None:
                        n["pitch"] = alt
            all_notes.extend(entry)

        # Fill trailing beat gaps in m25..m26 with free counterpoint
        str_end = str_start + float(str_m) * beats_per_bar
        for v_id in (4, 3, 2, 1):
            v_notes = [n for n in all_notes if int(n["voice"]) == v_id and float(n["offset"]) >= str_start]
            last_end = max((float(n["offset"]) + float(n["duration"]) for n in v_notes), default=str_start)
            if last_end < str_end - 0.05:
                tail = self._generate_counterpoint_line(
                    voice=v_id,
                    start_offset=last_end,
                    end_offset=str_end,
                    existing_notes=all_notes,
                    scale=scale_i,
                    beats_per_bar=beats_per_bar,
                    prev_pitch=v_notes[-1]["pitch"] if v_notes else None,
                    allow_breathing_rest=(v_id in (2, 3)),
                    seed_offset=90 + v_id,
                )
                all_notes.extend(tail)

        # ------------------------------------------------------------------
        # 6. DOMINANT PEDAL & FINAL AUTHENTIC CADENCE (m27 .. m32)
        # ------------------------------------------------------------------
        ped_start = str_end
        ped_bars = max(2, cad_m - 1)
        ped_end = ped_start + float(ped_bars) * beats_per_bar

        # Bass holds Dominant (5) pedal for ped_bars measures
        pedal_pitch = _snap_to_range(36 + dom_pc, 4)
        for k in range(ped_bars):
            all_notes.append(
                {
                    "pitch": pedal_pitch,
                    "duration": beats_per_bar,
                    "offset": round(ped_start + k * beats_per_bar, 4),
                    "voice": 4,
                }
            )

        # Upper voices build imitative tension over Dominant pedal
        for k in range(ped_bars):
            bar_off = ped_start + k * beats_per_bar
            if k % 2 == 0:
                m_top = self._place_diatonic_motif(motif, bar_off, k // 2, 1, scale_i, invert=False)
                all_notes.extend(m_top)
            else:
                s_line = self._generate_counterpoint_line(
                    voice=1,
                    start_offset=bar_off,
                    end_offset=bar_off + beats_per_bar,
                    existing_notes=all_notes,
                    scale=scale_i,
                    beats_per_bar=beats_per_bar,
                    prefer_pcs=[dom_pc, (tonic_pc + 2) % 12, (tonic_pc + 11) % 12],
                    seed_offset=110 + k,
                )
                all_notes.extend(s_line)
            for v_id in (2, 3):
                line = self._generate_counterpoint_line(
                    voice=v_id,
                    start_offset=bar_off,
                    end_offset=bar_off + beats_per_bar,
                    existing_notes=all_notes,
                    scale=scale_i,
                    beats_per_bar=beats_per_bar,
                    prefer_pcs=[dom_pc, (dom_pc + 4) % 12, (dom_pc + 7) % 12],
                    allow_breathing_rest=(k == 0 and v_id == 2),
                    seed_offset=120 + k * 3 + v_id,
                )
                all_notes.extend(line)

        # Final measure: authentic V -> I cadence (S: 7->1, A: 2->3, T: 5->5, B: 5->1)
        cadence = self._build_final_cadence(ped_end, tonic_pc, is_minor, beats_per_bar)
        all_notes.extend(cadence)

        all_notes.sort(key=lambda n: (float(n["offset"]), int(n["voice"])))
        all_notes = self.repair_voice_leading(all_notes, scale_i, protected_after=ped_end)
        return all_notes, cs1_template

    def repair_voice_leading(
        self,
        notes: Sequence[NoteDict],
        scale: Sequence[int],
        protected_after: Optional[float] = None,
        max_passes: int = 3,
    ) -> List[NoteDict]:
        """Minimal duration-preserving post-pass to reduce P5, P8, and voice crossings.

        Adjusts only the pitch of offending notes by small diatonic steps or octave shifts
        without introducing harsh m2/M7 clashes, keeping all rhythmic offsets intact.
        """
        repaired = [dict(n) for n in notes]
        scale_set = set(scale)

        def _active_at_idx(t: float, exclude_idx: int) -> List[Tuple[int, int]]:
            out: List[Tuple[int, int]] = []
            for j, nj in enumerate(repaired):
                if j == exclude_idx:
                    continue
                off_j = float(nj["offset"])
                dur_j = float(nj["duration"])
                if off_j - 0.005 <= t < off_j + dur_j - 0.005:
                    out.append((int(nj["voice"]), int(nj["pitch"])))
            return out

        def _is_safe_candidate(cand: int, voice: int, t: float, idx: int, prev_map: Dict[int, int]) -> bool:
            lo, hi = VOICE_RANGES[voice]
            if not (lo <= cand <= hi):
                return False
            if (cand % 12) not in scale_set:
                return False
            others = _active_at_idx(t, idx)
            for ov, op in others:
                # Prevent voice crossing
                if ov < voice and cand >= op:
                    return False
                if ov > voice and cand <= op:
                    return False
                # Prevent harsh m2/M7 clash
                if abs(cand - op) % 12 in (1, 11):
                    return False
                # Prevent introducing new parallel 5th/8th against previous slice
                if ov in prev_map and voice in prev_map:
                    dp_v = cand - prev_map[voice]
                    dp_o = op - prev_map[ov]
                    if dp_v != 0 and dp_o != 0:
                        iv_prev = abs(prev_map[voice] - prev_map[ov]) % 12
                        iv_curr = abs(cand - op) % 12
                        if iv_prev in (0, 7) and iv_curr == iv_prev:
                            return False
            return True

        def _find_best_replacement(idx: int, prev_map: Dict[int, int]) -> Optional[int]:
            n = repaired[idx]
            v = int(n["voice"])
            p0 = int(n["pitch"])
            t = float(n["offset"])
            # Prefer small diatonic steps first, then safe octave shifts
            deltas = [1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 12, -12]
            for d in deltas:
                cand = p0 + d
                if _is_safe_candidate(cand, v, t, idx, prev_map):
                    return cand
            return None

        for _ in range(max_passes):
            changed = 0
            # Collect sorted unique note onset times
            onsets = sorted({round(float(n["offset"]), 4) for n in repaired})
            prev_slice: Dict[int, int] = {}

            for t in onsets:
                if protected_after is not None and t >= protected_after - 0.01:
                    break
                cur_indices: Dict[int, int] = {}
                for i, n in enumerate(repaired):
                    off_i = float(n["offset"])
                    dur_i = float(n["duration"])
                    if off_i - 0.005 <= t < off_i + dur_i - 0.005:
                        cur_indices[int(n["voice"])] = i

                cur_pitches = {v: int(repaired[idx]["pitch"]) for v, idx in cur_indices.items()}

                # 1. Fix adjacent voice crossings (prefer adjusting inner voice first)
                for vu, vl in ((1, 2), (2, 3), (3, 4)):
                    if vu in cur_pitches and vl in cur_pitches and cur_pitches[vu] < cur_pitches[vl]:
                        # Prefer moving the voice that just attacked at time t
                        cand_voices = [vl, vu] if abs(float(repaired[cur_indices[vl]]["offset"]) - t) < 0.01 else [vu, vl]
                        for tv in cand_voices:
                            idx = cur_indices[tv]
                            if abs(float(repaired[idx]["offset"]) - t) > 0.01:
                                continue
                            new_p = _find_best_replacement(idx, prev_slice)
                            if new_p is not None:
                                repaired[idx]["pitch"] = new_p
                                cur_pitches[tv] = new_p
                                changed += 1
                                break

                # 2. Fix parallel 5ths and parallel 8ths across all active voice pairs
                active_vs = sorted(cur_pitches.keys())
                for a_pos in range(len(active_vs)):
                    for b_pos in range(a_pos + 1, len(active_vs)):
                        v1, v2 = active_vs[a_pos], active_vs[b_pos]
                        if v1 not in prev_slice or v2 not in prev_slice:
                            continue
                        p1_prev, p2_prev = prev_slice[v1], prev_slice[v2]
                        p1_curr, p2_curr = cur_pitches[v1], cur_pitches[v2]
                        dp1, dp2 = p1_curr - p1_prev, p2_curr - p2_prev
                        if dp1 == 0 or dp2 == 0:
                            continue
                        if (dp1 > 0 and dp2 > 0) or (dp1 < 0 and dp2 < 0):
                            iv_prev = abs(p1_prev - p2_prev) % 12
                            iv_curr = abs(p1_curr - p2_curr) % 12
                            if iv_prev in (0, 7) and iv_curr == iv_prev:
                                # Prefer moving an inner voice (2 or 3) that starts at t
                                order = sorted(
                                    (v1, v2),
                                    key=lambda vv: (
                                        0 if abs(float(repaired[cur_indices[vv]]["offset"]) - t) < 0.01 else 1,
                                        0 if vv in (2, 3) else 1,
                                    ),
                                )
                                for tv in order:
                                    idx = cur_indices[tv]
                                    if abs(float(repaired[idx]["offset"]) - t) > 0.01:
                                        continue
                                    new_p = _find_best_replacement(idx, prev_slice)
                                    if new_p is not None:
                                        repaired[idx]["pitch"] = new_p
                                        cur_pitches[tv] = new_p
                                        changed += 1
                                        break

                prev_slice = dict(cur_pitches)

            if changed == 0:
                break

        return repaired


if __name__ == "__main__":
    subj = [
        {"pitch": 67, "duration": 1.0, "offset": 0.0, "voice": 1},
        {"pitch": 69, "duration": 1.0, "offset": 1.0, "voice": 1},
        {"pitch": 71, "duration": 1.0, "offset": 2.0, "voice": 1},
        {"pitch": 72, "duration": 1.0, "offset": 3.0, "voice": 1},
        {"pitch": 74, "duration": 1.0, "offset": 4.0, "voice": 1},
        {"pitch": 72, "duration": 1.0, "offset": 5.0, "voice": 1},
        {"pitch": 71, "duration": 1.0, "offset": 6.0, "voice": 1},
        {"pitch": 72, "duration": 1.0, "offset": 7.0, "voice": 1},
    ]
    eng = FugueV6Engine()
    notes, cs1 = eng.generate_fugue(subj, target_measures=32)
    max_m = max(n["offset"] + n["duration"] for n in notes) / 4.0
    print(f"Generated Fugue V6: {len(notes)} notes, {max_m:.1f} measures, CS1={len(cs1)} notes.")
