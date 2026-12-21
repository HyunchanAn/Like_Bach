import torch
import torch.nn.functional as F
import pickle
import os
import sys

sys.path.append(os.getcwd())
from src.v5.models import UnifiedTransformerV5, BLOCK_SIZE
from src.v5.evaluator import (
    evaluate_composition_official,
    evaluate_fugue_structure,
    official_candidate_sort_key,
    repair_chorale_voice_leading,
)

from src.v4.models import BachTransformer, BachTokenizer
import src.v4.models as models
import sys
sys.modules["models"] = models
sys.modules["src.models"] = models

HF_REPO_ID = os.environ.get("LIKE_BACH_HF_REPO", "chemahc94/like-bach-models")


def _ensure_hf_artifact(local_path: str, hf_filename: str) -> str:
    if os.path.exists(local_path):
        return local_path
    try:
        import shutil
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(repo_id=HF_REPO_ID, filename=hf_filename)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        shutil.copy2(cached, local_path)
        print(f"Downloaded {hf_filename} from Hugging Face ({HF_REPO_ID}) -> {local_path}")
    except Exception as e:
        print(f"Warning: Hugging Face auto-download skipped for {hf_filename}: {e}")
    return local_path


def _load_weights_dict(model_path: str, device: str):
    st_path = os.path.splitext(model_path)[0] + ".safetensors"
    if os.path.exists(st_path):
        try:
            from safetensors.torch import load_file

            return load_file(st_path, device=device)
        except Exception:
            pass
    return torch.load(model_path, map_location=device, weights_only=True)


class HybridFugueEngine:
    def __init__(self, model_path='data/processed/v5/fugue_model_v5.pt', tokenizer_path='data/processed/v5/fugue_vocab_v5.pkl'):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # determine scale from model_path
        scale = "v5_pro"
        if "base" in model_path or model_path.endswith("fugue_model_v5.pt"): # Original v5 model was base
            scale = "v5_base"
        elif "large" in model_path:
            scale = "v5_large"
            
        _ensure_hf_artifact(tokenizer_path, "v5/fugue_vocab_v5.pkl")
        _ensure_hf_artifact(model_path, "v5/fugue_model_v5.pt")

        state_dict = None
        if os.path.exists(model_path) or os.path.exists(os.path.splitext(model_path)[0] + ".safetensors"):
            try:
                state_dict = _load_weights_dict(model_path, self.device)
                emb_w = state_dict.get("token_embedding_table.weight")
                if emb_w is not None:
                    emb_dim = emb_w.shape[1]
                    n_blocks = len({k.split(".")[1] for k in state_dict if k.startswith("blocks.")})
                    if emb_dim == 384:
                        scale = "small"
                    elif emb_dim == 768 and n_blocks == 12:
                        scale = "base"
                    elif emb_dim == 1024:
                        scale = "large"
                    else:
                        scale = "v5_pro"
            except Exception as e:
                print(f"Warning: Could not pre-inspect V5 weights: {e}")

        print(f"Initializing HybridFugueEngine with scale={scale} based on path {model_path}")
        from src.v5.models import BachTransformerConfig
        config = BachTransformerConfig(model_scale=scale, is_causal=True)
        
        try:
            with open(tokenizer_path, 'rb') as f:
                vocab_dict = pickle.load(f)
                class MockTokenizer: pass
                self.tokenizer = MockTokenizer()
                self.tokenizer.stoi = vocab_dict['stoi']
                self.tokenizer.itos = vocab_dict['itos']
                self.tokenizer.vocab_size = len(self.tokenizer.stoi)
                self.tokenizer.encode = lambda seq: [self.tokenizer.stoi.get(t, self.tokenizer.stoi.get("[UNK]", 0)) for t in seq]
        except Exception as e:
            from src.v5.models import BachTokenizerV5
            self.tokenizer = BachTokenizerV5()
            self.tokenizer.encode = lambda seq: [self.tokenizer.stoi.get(t, self.tokenizer.stoi.get("[UNK]", 0)) for t in seq]
            
        self.model = UnifiedTransformerV5(self.tokenizer.vocab_size, device=self.device, config=config).to(self.device)
        try:
            self.model.load_state_dict(_load_weights_dict(model_path, self.device))
            print(f"Successfully loaded V5 weights from {model_path}")
        except Exception as e:
            print(f"Warning: Could not load V5 weights: {e}")
            
        # Cache token mappings for fast NumPy validation
        self.token_pitches = {}
        self.token_durations = {}
        self.token_voices = {}
        for token, tid in self.tokenizer.stoi.items():
            if token.startswith("P"):
                try: self.token_pitches[tid] = int(token[1:])
                except Exception: pass
            elif token.startswith("D"):
                try: self.token_durations[tid] = float(token[1:])
                except Exception: pass
            elif token.startswith("[VOICE_"):
                try: self.token_voices[tid] = int(token[7])
                except Exception: pass

    def _filter_logits(self, logits, voice, last_pitch, already_generated_notes, current_offset, current_seq):
        masked_logits = logits.clone()
        SOFT_PENALTY_VALUE = 3.0
        
        VOICE_RANGES = {
            1: (60, 81), 
            2: (55, 76), 
            3: (48, 69), 
            4: (40, 64)  
        }
        
        v_min, v_max = VOICE_RANGES.get(voice, (40, 81))
        
        active_other_voices = []
        prev_other_voices = {}
        for note in already_generated_notes:
            if note['voice'] != voice:
                if note['offset'] <= current_offset < note['offset'] + note['duration']:
                    active_other_voices.append((note['voice'], note['pitch']))
                elif note['offset'] < current_offset:
                    prev_other_voices[note['voice']] = note['pitch']
                    
        counterpoint_violators = set()
        absolute_violators = set()
        
        for tid, p in self.token_pitches.items():
            if p < v_min or p > v_max:
                masked_logits[0, tid] = -1e9
                continue
                
            is_violator = False
            is_absolute_violator = False
            
            if last_pitch is not None:
                interval = abs(p - last_pitch)
                if interval > 12: 
                    is_violator = True
                elif interval in [6, 10, 11]: 
                    is_violator = True
            
            for other_v, other_p in active_other_voices:
                harm_interval = abs(p - other_p)
                if harm_interval == 0:
                    is_absolute_violator = True
                    break
                if harm_interval in [1, 11, 6]:
                    is_violator = True
                    break
                if last_pitch is not None and p != last_pitch:
                    prev_op = prev_other_voices.get(other_v)
                    if prev_op is not None and prev_op != other_p:
                        prev_mod = abs(last_pitch - prev_op) % 12
                        curr_mod = harm_interval % 12
                        if prev_mod in (0, 7) and curr_mod == prev_mod:
                            is_violator = True
                            break
                    
                if other_v < voice: 
                    if p >= other_p: 
                        is_absolute_violator = True
                        break
                    if voice in (2, 3) and (voice - other_v) == 1 and (other_p - p) > 12:
                        is_violator = True
                elif other_v > voice: 
                    if p <= other_p: 
                        is_absolute_violator = True
                        break
                    if other_v in (2, 3) and (other_v - voice) == 1 and (p - other_p) > 12:
                        is_violator = True
                        
            if is_absolute_violator:
                absolute_violators.add(tid)
                masked_logits[0, tid] = -1e9
            elif is_violator:
                counterpoint_violators.add(tid)
                masked_logits[0, tid] = -1e9
                                
        rest_tid = self.tokenizer.stoi.get("[REST]", None)
        
        for tid, dur in self.token_durations.items():
            if dur < 0.25:
                masked_logits[0, tid] = -1e9
                
        voice_tokens = []
        i = len(current_seq) - 1
        while i >= 0:
            t = current_seq[i]
            if t == f"[VOICE_{voice}]":
                j = i + 1
                while j < len(current_seq):
                    nt = current_seq[j]
                    if nt.startswith("[VOICE_") or nt.startswith("[BAR_") or nt == "[FINAL]":
                        break
                    voice_tokens.append(nt)
                    j += 1
                if voice_tokens:
                    break
            i -= 1

        expecting_duration = False
        if len(voice_tokens) >= 1:
            last_t = voice_tokens[-1]
            if last_t == "[REST]":
                expecting_duration = True
                for tid, dur in self.token_durations.items():
                    if dur > 2.0:
                        masked_logits[0, tid] = -1e9
                for tid in self.token_pitches:
                    masked_logits[0, tid] = -1e9
                if rest_tid is not None:
                    masked_logits[0, rest_tid] = -1e9
            elif last_t.startswith("P"):
                expecting_duration = True
                for tid in self.token_pitches:
                    masked_logits[0, tid] = -1e9
                if rest_tid is not None:
                    masked_logits[0, rest_tid] = -1e9
            elif last_t.startswith("D"):
                if len(voice_tokens) >= 2:
                    prev_t = voice_tokens[-2]
                    if prev_t == "[REST]":
                        if rest_tid is not None:
                            masked_logits[0, rest_tid] = -1e9
                            
        if rest_tid is not None and masked_logits[0, rest_tid] > -1e8:
            active_voices_count = 0
            for note in already_generated_notes:
                if note['offset'] <= current_offset < note['offset'] + note['duration']:
                    active_voices_count += 1
            if active_voices_count == 0 and len(already_generated_notes) > 0:
                masked_logits[0, rest_tid] = -1e9

        if rest_tid is not None and masked_logits[0, rest_tid] > -1e8:
            masked_logits[0, rest_tid] -= 5.5

        if not expecting_duration:
            num_active_pitches = sum([1 for tid in self.token_pitches if masked_logits[0, tid] > -1e8])
            if num_active_pitches < 3:
                for tid in counterpoint_violators:
                    if tid not in absolute_violators:
                        masked_logits[0, tid] = logits[0, tid] - SOFT_PENALTY_VALUE
                    
        return masked_logits

    @torch.no_grad()
    def generate_fugue(self, subject_notes, target_measures=16, temperature=0.55, refine_iters=3, stream_queue=None):
        if not subject_notes:
            self.last_official_evaluation = evaluate_composition_official([], include_jsymbolic=False)
            return []
        max_attempts = 1 if stream_queue is not None else int(os.environ.get("LIKE_BACH_FUGUE_ATTEMPTS", "3"))
        best_notes = None
        best_key = None
        for attempt in range(max_attempts):
            cand = self._generate_fugue_once(
                subject_notes,
                target_measures=target_measures,
                temperature=temperature,
                refine_iters=refine_iters,
                stream_queue=stream_queue if attempt == 0 else None,
            )
            eval_res = evaluate_composition_official(cand, include_jsymbolic=True)
            fstruct = evaluate_fugue_structure(cand, subject_notes)
            eval_res["fugue_structure"] = fstruct
            skey = official_candidate_sort_key(eval_res, target_measures=target_measures)
            # Combine empty-beat penalty with official counterpoint key
            empty_pen = 1 if fstruct["cont_empty_beat_rate"] > 0.15 else 0
            combined_key = (skey[0], skey[1], empty_pen, skey[2], skey[3], skey[4], skey[5], skey[6])
            if best_key is None or combined_key < best_key:
                best_key = combined_key
                best_notes = cand
                self.last_official_evaluation = eval_res
            if combined_key[:5] == (0, 0, 0, 0, 0):
                return cand
        return best_notes

    @torch.no_grad()
    def _generate_fugue_once(self, subject_notes, target_measures=16, temperature=0.55, refine_iters=3, stream_queue=None):
        import random
        if not subject_notes:
            return []
        
        subject_end_beat = max([n['offset'] + n['duration'] for n in subject_notes])
        subject_measures = int((subject_end_beat + 3.99) // 4)
        current_seq = []
        all_debug_logs = {}
        
        # 1. Exposition (V1 -> V2 -> V3 -> V4)
        last_pitches = {1: None, 2: None, 3: None, 4: None}
        
        m = 1
        end_m_exp = 4 * subject_measures
        measure_states = {}
        measure_retries = {}
        global_rollbacks = 0
        
        while m <= end_m_exp:
            if measure_retries.get(m, 0) == 0:
                measure_states[m] = (list(current_seq), dict(last_pitches))
            else:
                current_seq = list(measure_states[m][0])
                last_pitches = dict(measure_states[m][1])

            current_seq.append(f"[BAR_{m}]")
            debug_data_exp = {str(m): [f"=== Measure {m} Exposition (Retry: {measure_retries.get(m, 0)}) ===", "4성부 강제 스케줄링 진행 중"]}
            measure_failed = False
            
            for v in range(1, 5):
                current_seq.append(f"[VOICE_{v}]")
                
                entry_start_measure = (v - 1) * subject_measures + 1
                entry_end_measure = v * subject_measures
                
                if m >= entry_start_measure and m <= entry_end_measure:
                    # Forced Entry (Subject or Answer)
                    # Zero-shot 호환성을 위해 [SUBJECT_START], [ANSWER_START] 주입 보류 (Phase 2에서 적용)
                            
                    start_beat = (m - entry_start_measure) * 4.0
                    end_beat = start_beat + 4.0
                    notes_in_measure = [n for n in subject_notes if n['offset'] < end_beat and n['offset'] + n['duration'] > start_beat]
                    
                    if not notes_in_measure:
                        current_seq.extend(["[REST]", "D4.0"])
                    else:
                        transposition = 0
                        if v == 2: transposition = -7
                        elif v == 3: transposition = -12
                        elif v == 4: transposition = -19
                        
                        current_beat = start_beat
                        for n in sorted(notes_in_measure, key=lambda x: x['offset']):
                            if n['offset'] > current_beat:
                                rest_dur = n['offset'] - current_beat
                                current_seq.extend(["[REST]", f"D{round(rest_dur, 3)}"])
                                current_beat = n['offset']
                                
                            note_start = max(n['offset'], start_beat)
                            note_end = min(n['offset'] + n['duration'], end_beat)
                            note_dur = note_end - note_start
                            
                            if note_dur > 0:
                                p = int(n['pitch']) + transposition
                                current_seq.extend([f"P{p}", f"D{round(note_dur, 3)}"])
                                current_beat += note_dur
                                last_pitches[v] = p
                                
                        if current_beat < end_beat:
                            rest_dur = end_beat - current_beat
                            current_seq.extend(["[REST]", f"D{round(rest_dur, 3)}"])
                            
                elif m < entry_start_measure:
                    # Voice hasn't entered yet -> Rest
                    current_seq.extend(["[REST]", "D4.0"])
                    
                else:
                    # Voice has already entered -> AI generated Counterpoint
                    idx = torch.tensor([self.tokenizer.encode(current_seq)], dtype=torch.long, device=self.device)
                    target_offset = m * 4.0
                    import time
                    start_time = time.time()
                    invalid_strikes = 0
                    
                    for _ in range(120): # increased from 60 to 120 with timeout guards
                        if time.time() - start_time > 5.0:
                            print(f"Measure {m} Voice {v} Timeout!")
                            measure_failed = True
                            break
                            
                        logits, _ = self.model(idx[:, -BLOCK_SIZE:])
                        
                        current_notes, voice_offsets = self._parse_v5_tokens_with_offsets(current_seq)
                        current_offset = voice_offsets[v]
                        
                        filtered_logits = self._filter_logits(
                            logits=logits[:, -1, :],
                            voice=v,
                            last_pitch=last_pitches[v],
                            already_generated_notes=current_notes,
                            current_offset=current_offset,
                            current_seq=current_seq
                        )
                        
                        probs = F.softmax(filtered_logits / temperature, dim=-1)
                        idx_next = torch.multinomial(probs, num_samples=1)
                        token = self.tokenizer.itos.get(idx_next.item(), "[UNK]")
                        
                        if token == "[UNK]" or (token.startswith("D") and (len(current_seq) == 0 or not (current_seq[-1].startswith("P") or current_seq[-1] == "[REST]"))):
                            invalid_strikes += 1
                        else:
                            invalid_strikes = 0
                        
                        if token.startswith("[VOICE_") or token.startswith("[BAR_") or token == "[FINAL]" or invalid_strikes >= 5:
                            if invalid_strikes >= 5:
                                print(f"Measure {m} Voice {v} Max Invalid Strikes Reached!")
                                measure_failed = True
                            break
                            
                        if token.startswith("P"):
                            try:
                                p = int(token[1:])
                                last_pitches[v] = p
                            except Exception: pass
                            
                        idx = torch.cat((idx, idx_next), dim=1)
                        current_seq.append(token)
                        
                        if token.startswith("D"):
                            try:
                                val = float(token[1:])
                                current_offset += val
                                if current_offset >= target_offset:
                                    break
                            except Exception: pass
                            
                    # Fallback logic to pad measure if broken early
                    current_notes, voice_offsets = self._parse_v5_tokens_with_offsets(current_seq)
                    current_offset = voice_offsets.get(v, (m-1)*4.0)
                    target_offset = m * 4.0
                    if current_offset < target_offset:
                        remaining = target_offset - current_offset
                        if remaining > 4.0: remaining = 4.0
                        current_seq.extend(["[REST]", f"D{round(remaining, 3)}"])
                        
                    if measure_failed:
                        break

            if measure_failed:
                if stream_queue:
                    stream_queue.put({"type": "retry", "message": f"Rollback Measure {m}"})
                measure_retries[m] = measure_retries.get(m, 0) + 1
                if measure_retries[m] > 3:
                    if m == 1:
                        print("Fugue completely failed at measure 1")
                        break
                    measure_retries[m] = 0
                    global_rollbacks += 1
                    if global_rollbacks > 20:
                        print("Too many global rollbacks in Exposition")
                        break
                    m -= 1
                continue
                        
            if stream_queue:
                stream_queue.put({"type": "chunk", "notes": self._parse_v5_tokens(current_seq), "debug": debug_data_exp})
            
            for measure, logs in debug_data_exp.items():
                if measure not in all_debug_logs:
                    all_debug_logs[measure] = []
                all_debug_logs[measure].extend(logs)
                
            measure_retries[m] = 0
            m += 1
                
        # 2. Continuation (Let AI generate freely, but ENFORCE scaffolding)
        end_m_cont = target_measures
        global_rollbacks = 0
        while m <= end_m_cont:
            if measure_retries.get(m, 0) == 0:
                measure_states[m] = (list(current_seq), dict(last_pitches))
            else:
                current_seq = list(measure_states[m][0])
                last_pitches = dict(measure_states[m][1])

            if m % 8 == 0:
                current_seq.append("[EPISODE_MODULATION]")
            current_seq.append(f"[BAR_{m}]")
            debug_data_cont = {str(m): [f"=== Measure {m} Generation Start (Retry: {measure_retries.get(m, 0)}) ===", "AI 자유 대위법 전개 중..."]}
            measure_failed = False
            
            # Determine formal Middle Entry anchor (first measure after Exposition, transposed -5/+7/0 to fit range)
            middle_entry_start_m = end_m_exp + 1
            middle_entry_end_m = min(target_measures - 2, middle_entry_start_m + subject_measures - 1)
            middle_entry_voice = 1 if (m % 2 == 1 or subject_measures >= 1) else 2
            use_middle_entry = (
                os.environ.get("LIKE_BACH_FUGUE_MIDDLE_ENTRY", "1") != "0"
                and target_measures >= end_m_exp + subject_measures + 2
                and middle_entry_start_m <= m <= middle_entry_end_m
            )
            use_final_cadence = (
                os.environ.get("LIKE_BACH_FUGUE_CADENCE", "1") != "0"
                and m == target_measures
            )

            # Infer tonic pitch class from first subject note (reliable Baroque opening pitch)
            subj_tonic_pc = int(subject_notes[0]["pitch"]) % 12 if subject_notes else 0
            subj_dom_pc = (subj_tonic_pc + 7) % 12

            for v in range(1, 5):
                current_seq.append(f"[VOICE_{v}]")

                # A. Formal Middle Entry in Continuation (Voice 1 restated in Tonic or Dominant/Subdominant)
                if use_middle_entry and v == middle_entry_voice:
                    start_beat = (m - middle_entry_start_m) * 4.0
                    end_beat = start_beat + 4.0
                    notes_in_m = [
                        n for n in subject_notes
                        if n["offset"] < end_beat and n["offset"] + n["duration"] > start_beat
                    ]
                    if notes_in_m:
                        # Choose transposition (+5 subdominant / -7 dominant / 0 tonic) keeping Soprano within C4..A5
                        best_trans = 0
                        for cand_t in (-5, 5, -7, 0):
                            ps = [int(n["pitch"]) + cand_t for n in notes_in_m]
                            if min(ps) >= 60 and max(ps) <= 81:
                                best_trans = cand_t
                                break
                        curr_b = start_beat
                        for n in sorted(notes_in_m, key=lambda x: x["offset"]):
                            if n["offset"] > curr_b:
                                current_seq.extend(["[REST]", f"D{round(n['offset'] - curr_b, 3)}"])
                                curr_b = n["offset"]
                            ns = max(n["offset"], start_beat)
                            ne = min(n["offset"] + n["duration"], end_beat)
                            nd = ne - ns
                            if nd > 0:
                                p_val = max(60, min(81, int(n["pitch"]) + best_trans))
                                current_seq.extend([f"P{p_val}", f"D{round(nd, 3)}"])
                                curr_b += nd
                                last_pitches[v] = p_val
                        if curr_b < end_beat:
                            current_seq.extend(["[REST]", f"D{round(end_beat - curr_b, 3)}"])
                        continue

                # B. Authentic Final Cadence (V -> I) on final measure
                if use_final_cadence:
                    # Determine major vs minor tonic triad from subject pitch classes
                    subj_pcs = {int(n["pitch"]) % 12 for n in subject_notes}
                    is_minor_mode = ((subj_tonic_pc + 3) % 12 in subj_pcs) and ((subj_tonic_pc + 4) % 12 not in subj_pcs)
                    # Beats 0..2: Dominant (V); Beats 2..4: Tonic (I) with consonant spacing
                    def _nearest_in_range(pc, lo, hi, target):
                        cands = [p for p in range(lo, hi + 1) if p % 12 == pc]
                        if not cands:
                            return target
                        return min(cands, key=lambda p: abs(p - target))

                    if v == 4:
                        # Bass: V (5) -> I (1)
                        p_dom = _nearest_in_range(subj_dom_pc, 40, 52, 43)
                        p_ton = _nearest_in_range(subj_tonic_pc, 40, 55, p_dom + 5 if p_dom + 5 <= 55 else p_dom - 7)
                        if (p_ton - p_dom) % 12 != 5:
                            p_ton = _nearest_in_range(subj_tonic_pc, 40, 58, p_dom + 5)
                    elif v == 3:
                        # Tenor: common tone 5 -> 5 (oblique motion, zero parallels)
                        p_dom = _nearest_in_range(subj_dom_pc, 50, 62, 55)
                        p_ton = p_dom
                    elif v == 2:
                        # Alto: 2 -> 3 (stepwise resolution into tonic 3rd)
                        p_dom = _nearest_in_range((subj_tonic_pc + 2) % 12, 57, 68, 62)
                        p_ton = p_dom + (1 if is_minor_mode else 2)
                    else:
                        # Soprano: leading tone 7 -> 1 (classic authentic resolution)
                        p_ton = _nearest_in_range(subj_tonic_pc, 66, 79, 72)
                        p_dom = p_ton - 1

                    current_seq.extend([f"P{p_dom}", "D2.0", f"P{p_ton}", "D2.0"])
                    last_pitches[v] = p_ton
                    continue

                idx = torch.tensor([self.tokenizer.encode(current_seq)], dtype=torch.long, device=self.device)
                target_offset = m * 4.0

                # Generate notes for this voice until it tries to start a new voice or bar
                import time
                start_time = time.time()
                invalid_strikes = 0
                
                for _ in range(120): # increased from 60 to 120 with timeout guards
                    if time.time() - start_time > 5.0:
                        print(f"Measure {m} Voice {v} Timeout!")
                        measure_failed = True
                        break
                        
                    logits, _ = self.model(idx[:, -BLOCK_SIZE:])
                    
                    current_notes, voice_offsets = self._parse_v5_tokens_with_offsets(current_seq)
                    current_offset = voice_offsets[v]
                    
                    filtered_logits = self._filter_logits(
                        logits=logits[:, -1, :],
                        voice=v,
                        last_pitch=last_pitches[v],
                        already_generated_notes=current_notes,
                        current_offset=current_offset,
                        current_seq=current_seq
                    )
                    
                    # Prevent generating structural tokens in the middle of a voice
                    for tid, tok in self.tokenizer.stoi.items():
                        if tok in ["[SUBJECT]", "[ANSWER]", "[EPISODE]", "[EPISODE_MODULATION]", "[TS_4/4]", "[KEY_C]"]:
                            filtered_logits[0, tid] = -1e9
                    
                    probs = F.softmax(filtered_logits / temperature, dim=-1)
                    idx_next = torch.multinomial(probs, num_samples=1)
                    token = self.tokenizer.itos.get(idx_next.item(), "[UNK]")
                    
                    if token == "[UNK]" or (token.startswith("D") and (len(current_seq) == 0 or not (current_seq[-1].startswith("P") or current_seq[-1] == "[REST]"))):
                        invalid_strikes += 1
                    else:
                        invalid_strikes = 0
                    
                    if token.startswith("[BAR_") or token.startswith("[VOICE_") or token == "[FINAL]" or invalid_strikes >= 5:
                        if invalid_strikes >= 5:
                            print(f"Measure {m} Voice {v} Max Invalid Strikes Reached!")
                            measure_failed = True
                        break
                        
                    if token.startswith("P"):
                        try:
                            p = int(token[1:])
                            last_pitches[v] = p
                        except Exception: pass
                        
                    idx = torch.cat((idx, idx_next), dim=1)
                    current_seq.append(token)
                    
                    if token.startswith("D"):
                        try:
                            val = float(token[1:])
                            current_offset += val
                            if current_offset >= target_offset:
                                break
                        except Exception: pass
                        
                # Fallback logic to pad measure if broken early
                current_notes, voice_offsets = self._parse_v5_tokens_with_offsets(current_seq)
                current_offset = voice_offsets.get(v, (m-1)*4.0)
                target_offset = m * 4.0
                if target_offset - current_offset > 0.05:
                    remaining = target_offset - current_offset
                    if remaining > 4.0: remaining = 4.0
                    current_seq.extend(["[REST]", f"D{round(remaining, 3)}"])
                    
            if measure_failed:
                if stream_queue:
                    stream_queue.put({"type": "retry", "message": f"Rollback Measure {m}"})
                measure_retries[m] = measure_retries.get(m, 0) + 1
                if measure_retries[m] > 3:
                    if m == 4 * subject_measures + 1:
                        print("Fugue continuation failed entirely")
                        break
                    measure_retries[m] = 0
                    global_rollbacks += 1
                    if global_rollbacks > 20:
                        print("Too many global rollbacks in Continuation")
                        break
                    m -= 1
                continue
                
            if stream_queue:
                stream_queue.put({"type": "chunk", "notes": self._parse_v5_tokens(current_seq), "debug": debug_data_cont})
                
            # Save to debug document
            for measure, logs in debug_data_cont.items():
                if measure not in all_debug_logs:
                    all_debug_logs[measure] = []
                all_debug_logs[measure].extend(logs)
                
            measure_retries[m] = 0
            m += 1
                
        # Write the final debug document to disk
        try:
            import datetime
            os.makedirs("debug_logs", exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M")
            with open(f"debug_logs/DEBUG-V5-{timestamp}.txt", "w", encoding="utf-8") as f:
                f.write("=== V5 Hybrid Fugue Engine Neural Activity Console ===\n")
                for measure, logs in all_debug_logs.items():
                    f.write(f"=== Measure {measure} ===\n")
                    for log in logs:
                        f.write(f"{log}\n")
        except Exception as e:
            print("Failed to save debug document:", e)
            
        # 추론 연산 종료 후 VRAM 캐시 비우기 (메모리 단편화 및 누수 억제)
        try:
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
            
        return self._parse_v5_tokens(current_seq)

    def _parse_v5_tokens(self, tokens):
        notes, _ = self._parse_v5_tokens_with_offsets(tokens)
        return notes

    def _parse_v5_tokens_with_offsets(self, tokens):
        # Convert V5 tokens [BAR_x] [VOICE_y] Pxx Dxx back to absolute MIDI notes for the frontend
        notes = []
        current_bar = 0
        current_voice = 1
        voice_offsets = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
        
        for i, t in enumerate(tokens):
            if t.startswith("[BAR_"):
                try: 
                    current_bar = int(t[5:-1])
                    bar_start = (current_bar - 1) * 4.0
                    for v in voice_offsets:
                        if voice_offsets[v] < bar_start:
                            voice_offsets[v] = bar_start
                except Exception: pass
            elif t.startswith("[VOICE_"):
                try: 
                    current_voice = int(t[7:-1])
                    if current_voice not in voice_offsets:
                        voice_offsets[current_voice] = voice_offsets.get(1, 0.0)
                except Exception: pass
            elif t == "[REST]":
                dur = 1.0
                if i + 1 < len(tokens) and tokens[i+1].startswith("D"):
                    dur = float(tokens[i+1][1:])
                elif i + 2 < len(tokens) and tokens[i+2].startswith("D"):
                    dur = float(tokens[i+2][1:])
                voice_offsets[current_voice] += dur
            elif t.startswith("P"):
                p = int(t[1:])
                dur = 1.0
                if i + 1 < len(tokens) and tokens[i+1].startswith("D"):
                    dur = float(tokens[i+1][1:])
                elif i + 2 < len(tokens) and tokens[i+2].startswith("D"):
                    dur = float(tokens[i+2][1:])
                    
                notes.append({
                    "pitch": p,
                    "duration": dur,
                    "offset": voice_offsets[current_voice],
                    "voice": current_voice
                })
                voice_offsets[current_voice] += dur
                
        return notes, voice_offsets


class NeuralBachEngine:
    def __init__(self, model_path='data/processed/v4/bach_model.pt', tokenizer_path='data/processed/v4/tokenizer.pkl'):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        token_path = tokenizer_path if os.path.exists(tokenizer_path) else 'data/processed/v4/tokenizer.pkl'
        _ensure_hf_artifact(token_path, "v4/tokenizer.pkl")
        _ensure_hf_artifact(model_path, "v4/bach_model.pt")
        fugue_token_path = 'models/v4/fugue_vocab.pkl'
        
        if os.path.exists(token_path):
            with open(token_path, 'rb') as f:
                self.tokenizer = pickle.load(f)
        else:
            self.tokenizer = BachTokenizer()
            
        if os.path.exists(fugue_token_path):
            with open(fugue_token_path, 'rb') as f:
                self.fugue_tokenizer = pickle.load(f)
        else:
            self.fugue_tokenizer = self.tokenizer
            
        self.model = BachTransformer(self.tokenizer.vocab_size, device=self.device).to(self.device)
        self.fugue_model = BachTransformer(self.fugue_tokenizer.vocab_size, device=self.device).to(self.device)
        
        if os.path.exists(model_path):
            try:
                self.model.load_state_dict(_load_weights_dict(model_path, self.device))
                self.model.eval()
            except Exception: pass
            
        fugue_model_path = 'models/v4/fugue_model.pt'
        if os.path.exists(fugue_model_path):
            try:
                self.fugue_model.load_state_dict(torch.load(fugue_model_path, map_location=self.device))
                self.fugue_model.eval()
                print("Dual Neural Engine (Chorale & Fugue) loaded.")
            except Exception: pass

        # Pre-build a map of token IDs to pitch and duration values for fast logit masking
        self.token_pitches = {}
        self.token_voices = {}
        self.token_durations = {}
        self.bad_pitch_indices = []
        
        # 성부별 허용 음역대를 더 엄격하게 제한 (시각적으로 너무 높은 덧줄이 생기지 않도록)
        # Soprano(V1): C4(60) ~ A5(81)
        # Alto(V2): F3(53) ~ D5(74)
        # Tenor(V3): A2(45) ~ G4(67)
        # Bass(V4): E2(40) ~ C4(60)
        allowed_ranges = {
            "[V1]": (60, 81),
            "[V2]": (53, 74),
            "[V3]": (45, 67),
            "[V4]": (40, 60)
        }
        
        for token, token_id in self.tokenizer.stoi.items():
            if token.startswith("[V"):
                self.token_voices[token_id] = token[:4]
                v = token[:4]
                try:
                    parts = token.split()
                    if len(parts) >= 2 and parts[1].startswith("P"):
                        pitch_val = int(parts[1][1:])
                        self.token_pitches[token_id] = pitch_val
                        if v in allowed_ranges:
                            min_p, max_p = allowed_ranges[v]
                            if pitch_val < min_p or pitch_val > max_p:
                                self.bad_pitch_indices.append(token_id)
                    if len(parts) >= 3 and parts[2].startswith("D"):
                        self.token_durations[token_id] = float(parts[2][1:])
                except Exception: pass

        self.fugue_token_pitches = {}
        self.fugue_token_voices = {}
        self.fugue_token_durations = {}
        self.fugue_bad_pitch_indices = []
        self.fugue_token_times = {}
        self.fugue_token_remains = []
        
        for token, token_id in self.fugue_tokenizer.stoi.items():
            if token.startswith("[TIME_"):
                try:
                    self.fugue_token_times[token_id] = float(token[6:-1])
                except Exception: pass
            elif token.startswith("[REMAIN_"):
                self.fugue_token_remains.append(token_id)
            elif token.startswith("[V"):
                self.fugue_token_voices[token_id] = token[:4]
                v = token[:4]
                try:
                    parts = token.split()
                    if len(parts) >= 2 and parts[1].startswith("P"):
                        pitch_val = int(parts[1][1:])
                        self.fugue_token_pitches[token_id] = pitch_val
                        if v in allowed_ranges:
                            min_p, max_p = allowed_ranges[v]
                            if pitch_val < min_p or pitch_val > max_p:
                                self.fugue_bad_pitch_indices.append(token_id)
                    if len(parts) >= 3 and parts[2].startswith("D"):
                        self.fugue_token_durations[token_id] = float(parts[2][1:])
                except Exception: pass

    def _get_active_pitches_at_current_time(self, current_seq):
        active_pitches = set()
        for token in reversed(current_seq):
            if token.startswith("[TIME_"):
                break
            if token.startswith("[V"):
                try:
                    parts = token.split()
                    if len(parts) >= 2 and parts[1].startswith("P"):
                        active_pitches.add(int(parts[1][1:]))
                except Exception:
                    pass
        return active_pitches

    def _get_active_voices_at_current_time(self, current_seq):
        active_voices = set()
        for token in reversed(current_seq):
            if token.startswith("[TIME_"):
                break
            if token.startswith("[V"):
                active_voices.add(token[:4])
        return active_voices

    def _get_voice_pitch_map_at_slice(self, current_seq, skip_current=False):
        """Return {voice_str: pitch_int} for the current or immediately previous [TIME_] slice."""
        voice_map = {}
        seen_time = 0
        for token in reversed(current_seq):
            if token.startswith("[TIME_"):
                if not skip_current:
                    break
                seen_time += 1
                if seen_time >= 2:
                    break
                continue
            if skip_current and seen_time == 0:
                continue
            if token.startswith("[V") and len(token) >= 4:
                v_tag = token[:4]
                if v_tag not in voice_map:
                    try:
                        parts = token.split()
                        if len(parts) >= 2 and parts[1].startswith("P"):
                            voice_map[v_tag] = int(parts[1][1:])
                    except Exception:
                        pass
        return voice_map

    def _resolve_key_token(self, key_hint=None):
        """Normalize an input key signature hint to a valid V4 tokenizer [KEY_*] token."""
        if not key_hint:
            return "[KEY_C]"
        k = str(key_hint).strip().replace("b", "-")
        # Guard against uppercase B- confusion; keep tonic uppercase and optional minor 'm'
        if k.startswith("[KEY_") and k.endswith("]"):
            cand = k
        else:
            cand = f"[KEY_{k}]"
        if cand in self.tokenizer.stoi:
            return cand
        if len(k) >= 1:
            alt = f"[KEY_{k[0].upper()}{k[1:]}]"
            if alt in self.tokenizer.stoi:
                return alt
        return "[KEY_C]"

    def _apply_chorale_voice_leading_mask(self, logits_1d, current_seq, t_pitches, t_voices):
        """Apply real-time logit penalties for parallel 5ths/8ths, voice crossings, and upper-part spacing.
        Batched index update avoids per-token CUDA synchronization overhead.
        """
        curr_map = self._get_voice_pitch_map_at_slice(current_seq, skip_current=False)
        prev_map = self._get_voice_pitch_map_at_slice(current_seq, skip_current=True)
        if not curr_map:
            return

        voice_order = {"[V1]": 1, "[V2]": 2, "[V3]": 3, "[V4]": 4}
        cross_ids = []
        spacing_ids = []
        parallel_ids = []

        # Cache (voice_tag -> list of (tid, pitch)) once per tokenizer dict id
        cache = getattr(self, "_vl_voice_cache", None)
        if cache is None:
            cache = {}
            self._vl_voice_cache = cache
        cache_key = id(t_voices)
        by_voice = cache.get(cache_key)
        if by_voice is None:
            by_voice = {}
            for tid, v_tag in t_voices.items():
                if v_tag in voice_order and tid in t_pitches:
                    by_voice.setdefault(v_tag, []).append((tid, t_pitches[tid]))
            cache[cache_key] = by_voice

        for v_tag, pairs in by_voice.items():
            if v_tag in curr_map:
                continue
            v_idx = voice_order[v_tag]
            has_prev = v_tag in prev_map
            prev_p_v = prev_map.get(v_tag)

            # Precompute active moving voices for parallel 5th/8th check
            moving_others = []
            if has_prev:
                for other_v, curr_p_other in curr_map.items():
                    if other_v in prev_map and curr_p_other != prev_map[other_v]:
                        prev_iv = abs(prev_p_v - prev_map[other_v]) % 12
                        if prev_iv in (0, 7):
                            moving_others.append((curr_p_other, prev_iv))

            higher_others = [(o_idx, op) for ov, op in curr_map.items() for o_idx in (voice_order.get(ov),) if o_idx is not None and o_idx < v_idx]
            lower_others = [(o_idx, op) for ov, op in curr_map.items() for o_idx in (voice_order.get(ov),) if o_idx is not None and o_idx > v_idx]

            for tid, p in pairs:
                for o_idx, other_p in higher_others:
                    if p > other_p:
                        cross_ids.append(tid)
                        break
                    if v_idx in (2, 3) and (v_idx - o_idx) == 1 and (other_p - p) > 12:
                        spacing_ids.append(tid)
                for o_idx, other_p in lower_others:
                    if p < other_p:
                        cross_ids.append(tid)
                        break
                    if o_idx in (2, 3) and (o_idx - v_idx) == 1 and (p - other_p) > 12:
                        spacing_ids.append(tid)
                if moving_others and p != prev_p_v:
                    for curr_p_other, prev_iv in moving_others:
                        if abs(p - curr_p_other) % 12 == prev_iv:
                            parallel_ids.append(tid)
                            break

        cross_pen = float(os.environ.get("LIKE_BACH_CROSS_PEN", "16.0"))
        space_pen = float(os.environ.get("LIKE_BACH_SPACE_PEN", "6.0"))
        par_pen = float(os.environ.get("LIKE_BACH_PAR_PEN", "9.0"))
        if cross_ids:
            logits_1d[torch.tensor(cross_ids, dtype=torch.long, device=logits_1d.device)] -= cross_pen
        if spacing_ids:
            logits_1d[torch.tensor(spacing_ids, dtype=torch.long, device=logits_1d.device)] -= space_pen
        if parallel_ids:
            logits_1d[torch.tensor(parallel_ids, dtype=torch.long, device=logits_1d.device)] -= par_pen


    @torch.no_grad()
    def generate_response(self, subject_notes, target_measures=16, temperature=0.8, refine_iters=3, key_hint=None):
        if not subject_notes:
            self.last_official_evaluation = evaluate_composition_official([], include_jsymbolic=False)
            return []
        best_notes = None
        best_key = None
        max_attempts = 5

        for _attempt in range(max_attempts):
            notes = self._generate_single_response(
                subject_notes,
                target_measures,
                temperature,
                refine_iters,
                key_hint=key_hint,
            )
            if os.environ.get("LIKE_BACH_CHORALE_REPAIR", "1") != "0":
                notes = repair_chorale_voice_leading(notes)
            eval_res = evaluate_composition_official(notes, include_jsymbolic=True)
            sort_key = official_candidate_sort_key(eval_res, target_measures=target_measures)

            if best_key is None or sort_key < best_key:
                best_key = sort_key
                best_notes = notes
                self.last_official_evaluation = eval_res

            # Early accept if full length, 0 span viol, 0 P5/P8, 0 crossings, 0 spacing viol, close to Bach corpus
            if sort_key[:5] == (0, 0, 0, 0, 0) and sort_key[6] <= 0.15:
                return notes

        return best_notes

    @torch.no_grad()
    def generate_fugue(self, subject_notes, target_measures=16, temperature=0.8, refine_iters=3, stream_queue=None):
        if not subject_notes:
            self.last_official_evaluation = evaluate_composition_official([], include_jsymbolic=False)
            return []
        best_notes = None
        best_key = None
        max_attempts = 5

        for attempt in range(max_attempts):
            if stream_queue and attempt > 0:
                stream_queue.put({"type": "retry", "attempt": attempt + 1})

            notes = self._generate_single_fugue_response(subject_notes, target_measures, temperature, refine_iters, stream_queue)
            eval_res = evaluate_composition_official(notes, include_jsymbolic=True)
            sort_key = official_candidate_sort_key(eval_res, target_measures=target_measures)

            if best_key is None or sort_key < best_key:
                best_key = sort_key
                best_notes = notes
                self.last_official_evaluation = eval_res

            if sort_key[:5] == (0, 0, 0, 0, 0) and sort_key[6] <= 0.15:
                return notes

        return best_notes

    def _generate_single_fugue_response(self, subject_notes, target_measures=16, temperature=0.8, refine_iters=3, stream_queue=None):
        raw_key = "C"  
        current_seq = [f"[KEY_{raw_key}]", "[TS_4/4]", "[SUBJECT]"]
        last_measure_idx = -1
        
        debug_logs = {}
        def add_debug(m_idx, msg):
            if m_idx not in debug_logs:
                debug_logs[m_idx] = []
            debug_logs[m_idx].append(msg)
            
        if not subject_notes:
            return []
            
        subject_end_off = max([float(n['offset']) + float(n['duration']) for n in subject_notes])
        answer_start_off = float(int((subject_end_off + 3.99) // 4) * 4) 
        
        forced_notes = []
        for n in subject_notes:
            off = round(float(n['offset']), 3)
            dur = round(float(n['duration']), 3)
            p = int(n['pitch'])
            
            forced_notes.append({"offset": off, "pitch": p, "duration": dur, "voice": "[V1]"})
            
            ans_off = round(off + answer_start_off, 3)
            forced_notes.append({"offset": ans_off, "pitch": p - 7, "duration": dur, "voice": "[V2]"})
            
            sub2_off = round(off + answer_start_off * 2, 3)
            forced_notes.append({"offset": sub2_off, "pitch": p - 12, "duration": dur, "voice": "[V3]"})
            
            ans2_off = round(off + answer_start_off * 3, 3)
            forced_notes.append({"offset": ans2_off, "pitch": p - 19, "duration": dur, "voice": "[V4]"})
            
        forced_notes.sort(key=lambda x: (x['offset'], x['voice']))
        
        curr_measure = 0
        current_offset = 0.0
        
        # 1. Phase 3: 강제 5도 이조 (Rule-based Exposition) + 푸가 대위법 결합
        for fn in forced_notes:
            off = fn['offset']
            if off >= target_measures * 4.0: break
            curr_measure = int(off // 4)
            
            if curr_measure > last_measure_idx:
                remain = max(0, target_measures - curr_measure)
                current_seq.append(f"[REMAIN_{remain}]")
                last_measure_idx = curr_measure
            
            if off > current_offset or current_offset == 0.0:
                current_seq.append(f"[TIME_{off}]")
                current_offset = off
            
            v = fn['voice']
            p = fn['pitch']
            d = fn['duration']
            
            # [SUBJECT] 및 [ANSWER] 마커 주입
            if off == 0.0 and v == "[V1]":
                current_seq.append("[SUBJECT]")
                add_debug(curr_measure, "토큰: [SUBJECT] (주제부 시작 - 소프라노)")
            elif off == answer_start_off and v == "[V2]":
                current_seq.append("[ANSWER]")
                add_debug(curr_measure, f"토큰: [ANSWER] ({answer_start_off}박자 - 알토 응답)")
            elif off == answer_start_off * 2.0 and v == "[V3]":
                current_seq.append("[SUBJECT]")
                add_debug(curr_measure, f"토큰: [SUBJECT] ({answer_start_off * 2.0}박자 - 테너 옥타브 하강 주제)")
            elif off == answer_start_off * 3.0 and v == "[V4]":
                current_seq.append("[ANSWER]")
                add_debug(curr_measure, f"토큰: [ANSWER] ({answer_start_off * 3.0}박자 - 베이스 12도 하강 응답)")
                
            current_seq.append(f"{v} P{p} D{d}")
            add_debug(curr_measure, f"토큰: {v} P{p} D{d} (규칙 기반 강제 주입)")
            
            # 대주제(Countersubject) AI 생성 호출
            if v == "[V2]":
                add_debug(curr_measure, "-> [V1] 대주제(CS1) AI 생성 호출")
                self._fill_voices(current_seq, target_measures, curr_measure, temperature, ["[V1]"], p, use_fugue_model=True)
            elif v == "[V3]":
                add_debug(curr_measure, "-> [V1, V2] 대주제(CS2, CS1) AI 생성 호출")
                self._fill_voices(current_seq, target_measures, curr_measure, temperature, ["[V1]", "[V2]"], p, use_fugue_model=True)
            elif v == "[V4]":
                add_debug(curr_measure, "-> [V1, V2, V3] 대주제(CS3, CS2, CS1) AI 생성 호출")
                self._fill_voices(current_seq, target_measures, curr_measure, temperature, ["[V1]", "[V2]", "[V3]"], p, use_fugue_model=True)

        current_seq.append("[EPISODE]")
        add_debug(curr_measure, "토큰: [EPISODE] (자유 대위법 전개 시작)")
                
        # 2. AI 자유 작곡 (Continuation - Episode)
        max_new_tokens = 2000
        for _ in range(max_new_tokens):
            if curr_measure >= target_measures:
                break
                
            try:
                current_idx = torch.tensor([self.fugue_tokenizer.encode(current_seq)], dtype=torch.long, device=self.device)
                logits, _ = self.fugue_model(current_idx[:, -BLOCK_SIZE:])
                
                if curr_measure >= target_measures - 1:
                    f_idx = self.fugue_tokenizer.stoi.get("[FINAL]", -1)
                    if f_idx != -1: logits[0, -1, f_idx] += 2.0
                elif curr_measure < target_measures - 1:
                    f_idx = self.fugue_tokenizer.stoi.get("[FINAL]", -1)
                    if f_idx != -1: logits[0, -1, f_idx] = -1e9
                
                # 1. 2옥타브 범위 이탈 토큰 원천 차단
                if self.fugue_bad_pitch_indices:
                    logits[0, -1, self.fugue_bad_pitch_indices] = -1e9
                
                # REMAIN 토큰 원천 차단 (UI 로직과 맞지 않음)
                if self.fugue_token_remains:
                    logits[0, -1, self.fugue_token_remains] = -1e9
                    
                # 시간 역행 및 비정상적 점프 차단 (현재 offset보다 작거나 4.0박자 초과 시 억제)
                bad_time_indices = [tid for tid, t_val in self.fugue_token_times.items() if t_val <= current_offset or t_val > current_offset + 4.0]
                if bad_time_indices:
                    logits[0, -1, bad_time_indices] = -1e9
                
                active_pitches = self._get_active_pitches_at_current_time(current_seq)
                if active_pitches:
                    bad_indices = [tid for tid, p in self.fugue_token_pitches.items() if p in active_pitches]
                    if bad_indices: logits[0, -1, bad_indices] = -1e9
                
                active_voices = self._get_active_voices_at_current_time(current_seq)
                if active_voices:
                    bad_voice_indices = [tid for tid, voice in self.fugue_token_voices.items() if voice in active_voices]
                    if bad_voice_indices: logits[0, -1, bad_voice_indices] = -1e9
                    
                    # 바로크 폴리포니(대위법) 텍스처 보존: 한 오프셋에 이미 2성부 이상 존재하면
                    # 추가적인 성부 쌓기를 강력 억제하여 듬성듬성하고 역동적인 선율선을 유도합니다.
                    if len(active_voices) >= 2:
                        all_voice_indices = [tid for tid in self.fugue_token_voices.keys()]
                        logits[0, -1, all_voice_indices] -= 15.0
                
                # 질질 끄는 음표 방지: 온음표(D4.0) 및 점2분음표(D3.0) 억제, 그리고 직전과 완전히 동일한 노트 반복 시 강력한 페널티
                if curr_measure < target_measures - 1:
                    bad_dur_indices = [tid for tid, dur in self.fugue_token_durations.items() if dur >= 3.0]
                    if bad_dur_indices: logits[0, -1, bad_dur_indices] = -1e9
                    
                    # 32분음표 차단 및 16분음표 억제 (VexFlow 겹침 방지)
                    too_short_indices = [tid for tid, dur in self.fugue_token_durations.items() if dur < 0.25]
                    if too_short_indices: logits[0, -1, too_short_indices] = -1e9
                    
                    short_dur_indices = [tid for tid, dur in self.fugue_token_durations.items() if dur == 0.25]
                    if short_dur_indices: logits[0, -1, short_dur_indices] -= 8.0
                    
                # Repetition Penalty
                last_few_tokens = current_seq[-10:]
                for tid in range(logits.shape[-1]):
                    tok = self.fugue_tokenizer.itos.get(tid, "")
                    if tok.startswith("[V") and tok in last_few_tokens:
                        logits[0, -1, tid] -= 5.0
                    
                probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                token = self.fugue_tokenizer.itos.get(idx_next.item(), "[UNK]")
                
                # 디버그 로그 작성
                logic_notes = []
                if token.startswith("[TIME_") and active_voices and len(active_voices) >= 2:
                    logic_notes.append("다성부 화음 밀집 억제(-15.0)로 인한 시간 진행")
                if token.startswith("[V") and token in last_few_tokens:
                    logic_notes.append("반복 페널티(-5.0) 극복하고 출력")
                if token.startswith("[V") and active_pitches and int(token.split()[1][1:]) in active_pitches:
                    logic_notes.append("유니즌 방지 페널티 극복")
                if token.startswith("[V") and self.fugue_token_durations.get(idx_next.item(), 1.0) <= 0.25:
                    logic_notes.append("초단기 음표 억제(-8.0) 페널티 극복")
                    
                log_msg = f"토큰: {token}"
                if logic_notes:
                    log_msg += f" ({', '.join(logic_notes)})"
                add_debug(curr_measure, log_msg)
                
                if token == "[FINAL]" and curr_measure >= target_measures:
                    current_seq.append(token)
                    add_debug(curr_measure, "토큰: [FINAL] (목표 마디 도달, 생성 정상 종료)")
                    break
 
                current_seq.append(token)
                
                if stream_queue and len(current_seq) % 5 == 0:
                    stream_queue.put({
                        "type": "chunk", 
                        "notes": self._parse_tokens_to_notes(current_seq),
                        "debug": debug_logs
                    })
                
                if token.startswith("[TIME_"):
                    try:
                        off = float(token[6:-1])
                        curr_measure = int(off // 4)
                        current_offset = off
                    except Exception: pass
                    
            except Exception as e:
                import traceback
                traceback.print_exc()
                break
 
        if refine_iters > 0:
            current_seq = self._refine_sequence(current_seq, refine_iters, temperature)
 
        notes = self._parse_tokens_to_notes(current_seq)
        if stream_queue:
            stream_queue.put({"type": "debug", "debug": debug_logs})
            
        try:
            import os
            import datetime
            os.makedirs("debug_logs", exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M")
            with open(f"debug_logs/DEBUG-{timestamp}.txt", "w", encoding="utf-8") as f:
                for measure, logs in debug_logs.items():
                    f.write(f"=== Measure {measure} ===\n")
                    for log in logs:
                        f.write(f"{log}\n")
        except Exception as e:
            print("Failed to save debug log:", e)
            
        return self._fix_silence_gaps(notes, target_measures * 4.0)

    def _generate_single_response(self, subject_notes, target_measures=16, temperature=0.8, refine_iters=3, key_hint=None):
        key_token = self._resolve_key_token(key_hint)
        current_seq = [key_token, "[TS_4/4]"]
        last_measure_idx = -1
        
        # 1. 고정된 주제 노트를 딕셔너리로 관리 (오프셋 정렬)
        subject_map = {}
        for n in subject_notes:
            off = round(float(n['offset']), 3)
            subject_map[off] = n
  
        sorted_offsets = sorted(subject_map.keys())
        current_offset = 0.0
        curr_measure = 0

        # 2. 사용자 입력(Soprano) 기반의 1차 생성 (Guided Generation)
        for off in sorted_offsets:
            if off >= target_measures * 4.0: break
            curr_measure = int(off // 4)
            
            # 마디 변경 제어
            if curr_measure > last_measure_idx:
                remain = max(0, target_measures - curr_measure)
                current_seq.append(f"[REMAIN_{remain}]")
                last_measure_idx = curr_measure
                self._inject_roman_token(current_seq, temperature)
            
            current_seq.append(f"[TIME_{off}]")
            
            # 해당 지점에 주제(V1)가 있으면 그대로 사용
            n = subject_map[off]
            current_seq.append(f"[V1] P{int(n['pitch'])} D{round(float(n['duration']), 3)}")
            # 하성 3성부만 해당 오프셋에서 동일 리듬으로 생성
            self._fill_voices(current_seq, target_measures, curr_measure, temperature, ["[V2]", "[V3]", "[V4]"], int(n['pitch']))
            current_offset = off
            
        # 3. AI 자유 작곡 (Continuation)
        # 사용자의 입력이 끝난 시점부터 목표 마디 수까지 자유롭게 생성 (Auto-regressive)
        max_new_tokens = 2500
        for _ in range(max_new_tokens):
            if curr_measure >= target_measures:
                break
                
            try:
                current_idx = torch.tensor([self.tokenizer.encode(current_seq)], dtype=torch.long, device=self.device)
                logits, _ = self.model(current_idx[:, -BLOCK_SIZE:])
                
                # 목표 마디에 가까워지면 FINAL 유도
                if curr_measure >= target_measures - 1:
                    f_idx = self.tokenizer.stoi.get("[FINAL]", -1)
                    if f_idx != -1: logits[0, -1, f_idx] += 2.0
                
                # 1. 2옥타브 범위 이탈 토큰 원천 차단
                if self.bad_pitch_indices:
                    logits[0, -1, self.bad_pitch_indices] = -1e9
                
                # 유니즌 방지 마스킹
                active_pitches = self._get_active_pitches_at_current_time(current_seq)
                if active_pitches:
                    bad_indices = [tid for tid, p in self.token_pitches.items() if p in active_pitches]
                    if bad_indices:
                        logits[0, -1, bad_indices] = -1e9
                
                # 성부 중복 방지 마스킹
                active_voices = self._get_active_voices_at_current_time(current_seq)
                if active_voices:
                    bad_voice_indices = [tid for tid, v in self.token_voices.items() if v in active_voices]
                    if bad_voice_indices:
                        logits[0, -1, bad_voice_indices] = -1e9
                
                # 질질 끄는 음표 방지: 온음표(D4.0) 및 점2분음표(D3.0) 억제
                if curr_measure < target_measures - 1:
                    bad_dur_indices = [tid for tid, d in self.token_durations.items() if d >= 3.0]
                    if bad_dur_indices:
                        logits[0, -1, bad_dur_indices] = -1e9
                    
                    # 32분음표 등 지나치게 짧은 음표 차단 (0.25 미만)
                    short_dur_indices = [tid for tid, d in self.token_durations.items() if d < 0.25]
                    if short_dur_indices:
                        logits[0, -1, short_dur_indices] = -1e9
                        
                # Real-time voice-leading mask (parallel 5ths/8ths, voice crossing, S-A/A-T <= 12)
                self._apply_chorale_voice_leading_mask(
                    logits[0, -1, :],
                    current_seq,
                    self.token_pitches,
                    self.token_voices,
                )

                # Repetition Penalty
                last_few_tokens = current_seq[-10:]
                for tid in range(logits.shape[-1]):
                    tok = self.tokenizer.itos.get(tid, "")
                    if tok.startswith("[V") and tok in last_few_tokens:
                        logits[0, -1, tid] -= 5.0

                probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                token = self.tokenizer.itos.get(idx_next.item(), "[UNK]")
                
                if token == "[FINAL]":
                    if curr_measure >= target_measures:
                        current_seq.append(token)
                        break
                    else:
                        probs[0, idx_next.item()] = 0.0
                        idx_next = torch.multinomial(probs, num_samples=1)
                        token = self.tokenizer.itos.get(idx_next.item(), "[UNK]")
 
                current_seq.append(token)
                
                if token.startswith("[TIME_"):
                    try:
                        off = float(token[6:-1])
                        curr_measure = int(off // 4)
                    except Exception: pass
                    
            except Exception:
                continue
 
        if refine_iters > 0:
            current_seq = self._refine_sequence(current_seq, refine_iters, temperature)
 
        notes = self._parse_tokens_to_notes(current_seq)
        return self._fix_silence_gaps(notes, target_measures * 4.0)

    def _inject_roman_token(self, current_seq, temperature):
        try:
            current_idx = torch.tensor([self.tokenizer.encode(current_seq)], dtype=torch.long, device=self.device)
            logits, _ = self.model(current_idx[:, -BLOCK_SIZE:])
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            for _ in range(5):
                idx_next = torch.multinomial(probs, num_samples=1)
                token = self.tokenizer.itos.get(idx_next.item(), "[UNK]")
                if token.startswith("[ROMAN_"):
                    current_seq.append(token)
                    break
        except Exception: pass

    def _fill_voices(self, current_seq, target_measures, curr_measure, temperature, required_voices, base_pitch, use_fugue_model=False):
        found_voices = []
        model = self.fugue_model if use_fugue_model else self.model
        tokenizer = self.fugue_tokenizer if use_fugue_model else self.tokenizer
        
        t_pitches = self.fugue_token_pitches if use_fugue_model else self.token_pitches
        t_voices = self.fugue_token_voices if use_fugue_model else self.token_voices
        t_durations = self.fugue_token_durations if use_fugue_model else self.token_durations
        t_bad_pitch = self.fugue_bad_pitch_indices if use_fugue_model else self.bad_pitch_indices
        
        for retry in range(15):
            try:
                current_idx = torch.tensor([tokenizer.encode(current_seq)], dtype=torch.long, device=self.device)
                logits, _ = model(current_idx[:, -BLOCK_SIZE:])
                
                if curr_measure >= target_measures:
                    f_idx = tokenizer.stoi.get("[FINAL]", -1)
                    if f_idx != -1: logits[0, -1, f_idx] += 2.0
                
                if t_bad_pitch:
                    logits[0, -1, t_bad_pitch] = -1e9
                
                active_pitches = self._get_active_pitches_at_current_time(current_seq)
                if active_pitches:
                    bad_indices = [tid for tid, p in t_pitches.items() if p in active_pitches]
                    if bad_indices: logits[0, -1, bad_indices] = -1e9
                
                active_voices = self._get_active_voices_at_current_time(current_seq)
                if active_voices:
                    bad_voice_indices = [tid for tid, v in t_voices.items() if v in active_voices]
                    if bad_voice_indices: logits[0, -1, bad_voice_indices] = -1e9
                
                if curr_measure < target_measures - 1:
                    bad_dur_indices = [tid for tid, d in t_durations.items() if d >= 3.0]
                    if bad_dur_indices: logits[0, -1, bad_dur_indices] = -1e9

                if not use_fugue_model:
                    self._apply_chorale_voice_leading_mask(
                        logits[0, -1, :],
                        current_seq,
                        t_pitches,
                        t_voices,
                    )

                probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                token = tokenizer.itos.get(idx_next.item(), "[UNK]")
                
                prefix = token[:4]
                if prefix in required_voices and prefix not in found_voices:
                    current_seq.append(token)
                    found_voices.append(prefix)
                elif token == "[FINAL]" or token.startswith("[ROMAN_"):
                    current_seq.append(token)
                
                if len(found_voices) == len(required_voices): break
            except Exception: break
                
        default_pitches = {
            "[V1]": 70, # Soprano
            "[V2]": 63, # Alto
            "[V3]": 56, # Tenor
            "[V4]": 50  # Bass
        }
        for v in required_voices:
            if v not in found_voices:
                active_pitches = self._get_active_pitches_at_current_time(current_seq)
                candidate_pitch = default_pitches.get(v, 60)
                while candidate_pitch in active_pitches:
                    candidate_pitch -= 12
                current_seq.append(f"{v} P{candidate_pitch} D0.5")

    def _refine_sequence(self, full_seq, iters, temp):
        return full_seq # Refinement temporarily disabled for stability # Refinement temporarily disabled for stability

    def _parse_tokens_to_notes(self, tokens):
        raw_notes = []
        current_offset = 0.0
        seen_notes = set() # (voice, offset) 중복 방지
        
        for token in tokens:
            if token.startswith("[TIME_"):
                try: current_offset = float(token[6:-1])
                except Exception: pass
            elif token.startswith("[V"):
                try:
                    parts = token.split()
                    v_num = int(parts[0][2])
                    p = int(parts[1][1:])
                    d = float(parts[2][1:])
                    
                    key = (v_num, round(current_offset, 3))
                    if key not in seen_notes:
                        raw_notes.append({"pitch": p, "duration": d, "offset": current_offset, "voice": v_num})
                        seen_notes.add(key)
                except Exception: pass
                
        # 성부별 오버랩 방지 (단성부 타임라인 정돈)
        voice_groups = {1: [], 2: [], 3: [], 4: []}
        for n in raw_notes:
            voice_groups[n["voice"]].append(n)
            
        clean_raw_notes = []
        for v_num, v_notes in voice_groups.items():
            # 오프셋 기준으로 정렬
            v_notes.sort(key=lambda x: x["offset"])
            for i in range(len(v_notes)):
                curr_note = v_notes[i]
                if i < len(v_notes) - 1:
                    next_note = v_notes[i+1]
                    # 이전 노트의 끝나는 시간이 다음 노트의 시작 시간보다 뒤에 있으면
                    if curr_note["offset"] + curr_note["duration"] > next_note["offset"] + 0.001:
                        # 듀레이션을 겹치지 않게 단축
                        new_dur = next_note["offset"] - curr_note["offset"]
                        curr_note["duration"] = max(0.0, round(new_dur, 3))
                
                # 듀레이션이 유효한 음표만 추가
                if curr_note["duration"] > 0.01:
                    clean_raw_notes.append(curr_note)

        notes = []
        BEATS_PER_MEASURE = 4.0
        # 마디(Barline)를 넘어가는 긴 음표를 두 개의 독립된 음표로 강제 분리(Split)하여 
        # 타이가 아닌 각각 타건(Articulated)되도록 수정합니다.
        for n in clean_raw_notes:
            off = n["offset"]
            rem_dur = n["duration"]
            p = n["pitch"]
            v = n["voice"]
            
            while rem_dur > 0.001:
                measure_idx = int(off // BEATS_PER_MEASURE)
                measure_end = (measure_idx + 1) * BEATS_PER_MEASURE
                dur_in_measure = min(rem_dur, measure_end - off)
                
                notes.append({
                    "pitch": p, 
                    "duration": round(dur_in_measure, 3), 
                    "offset": round(off, 3), 
                    "voice": v
                })
                
                off += dur_in_measure
                rem_dur -= dur_in_measure
                
        return notes

    def _fix_silence_gaps(self, notes, max_time):
        # 무한 지속음 버그의 원인이 된 로직을 비활성화하고, 자연스러운 쉼표(Rests)를 허용합니다.
        # 음표를 늘리는 대신 원본 노트 그대로 반환하여 악보 상에서 빈 공간이 Rests로 올바르게 표시되도록 합니다.
        return notes

