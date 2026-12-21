# [ 261222 0040 메인 워크스테이션 ] V5.2 적대적 자기 감사(Adversarial Audit) 발견 결함 보고서

## 1. 감사 목적 및 범위

`feature/v5.2-quality-improvements` (`25154aa`)의 전처리, 학습, 익스포트, 추론, 사후 보정 코드를 전부 의심하는 관점에서 교차 검증하여, 기존 보고서에서 놓쳤던 4건의 실제 코드 결함과 1건의 통계 왜곡을 적발했다.

---

## 2. 적발된 실제 결함 5건

| 번호 | 심각도 | 위치 | 결함 내용 | 실측 근거 |
| :---: | :---: | :--- | :--- | :--- |
| `BUG-1` | CRITICAL | `src/v5/train_fugue.py` line 150 | `BachTransformerConfig`의 기본 `ignore_index=-1`이 `[PAD]` 토큰 ID(`250`)로 덮어씌워지지 않아, 손실 함수가 `[PAD]` 토큰까지 학습 및 평가하고 있었음 | `TRAIN` 청크 중 `28.9%`(`1,189,283 / 4,116,480`), `VAL` 청크 중 `48.3%`(`7,910 / 16,384`)가 `[PAD]`! 이전 보고서의 `Val Loss 0.7031`은 절반 가까운 패딩 예측으로 과소 추정된 수치임 |
| `BUG-2` | HIGH | `src/v5/neural_engine.py` line 552 vs 559 | `HybridFugueEngine._generate_fugue_once` 전개부(`Continuation`, `m=9..16`)에서 `target_offset = m * 4.0` 대입(line 559)이 `for _ in range(120):` 루프(line 552 `if current_offset >= target_offset: break`) 뒤에 위치해 있었음 | 매 마디 `v=1`이 직전 마디의 낡은 `target_offset`과 비교되어 음표 단 1개만 뽑고 즉시 탈출한 뒤 나머지 마디를 `[REST]`로 채우고 있었음 (`S:34.0` vs `A:46.7` 편차와 전개부 빈 박자 공백의 숨은 원인) |
| `BUG-3` | HIGH | `data/processed/v5/fugue_model_v5.onnx` | PyTorch 신형 dynamo exporter가 외부 가중치 파일(`fugue_model_v5.onnx.data`, `45.5 MB`)을 분리 저장하여 `.onnx` 본체(`890 KB`)가 단독 실행 불가능 상태였음 | `onnx size: 890,720 bytes`, `onnx.data exists: True (45,547,520 bytes)` |
| `BUG-4` | MEDIUM | `src/v5/evaluator.py` `repair_chorale_voice_leading` | 병행 5/8도 회피 시 `delta in (1, -1, 2, -2)` 후보가 기존 성부와의 거친 불협화음(단2도/장7도 `m2/M7`)을 검사하지 않아 불협화음 비율이 미세 상승함 | 코랄 16m `harsh m2/M7` 비율: `v2 1.79% -> v3 2.13%` (푸가 V5.2는 `4.62%`로 높음) |
| `BUG-5` | MEDIUM | `src/v5/train_fugue.py` 정규화 부족 | `V5.2`가 `Epoch 3`에서 최저 검증 손실을 찍은 직후 `Epoch 4~19` 내내 극심하게 과적합됨 (`Train 0.1051` vs `Test 2.0266`) | `dropout=0.0625`, `weight_decay=0.01`, `label_smoothing=0.0` 설정이 `38곡` 소규모 코퍼스 대비 지나치게 느슨함 |

---

## 3. 다중 브랜치 해결 전략 (보존적 버전 관리)

모든 실험 브랜치는 원격(`origin`)에 삭제 없이 영구 보존하며, 정량 지표로 생존한 개선만 최종 후보 브랜치(`release/v5.3-candidate`)로 병합한다.

1. `audit/v5.3-critical-fixes`: `BUG-1 ~ BUG-5` 전수 수정, 비패딩(`non-PAD`) 진짜 손실 기반 `V5.3` 재학습, 단일 파일 `.onnx` 익스포트(`dynamo=False`)
2. `exp/v5.3-fugue-formal-structure`: `audit/v5.3-critical-fixes` 기반 분기. 전개부 중간 주제 진입(`Middle Entry`) 앵커링 + 마지막 마디 정격종지(`V -> I`) 마스킹/앵커링 실험
3. `exp/v5.3-chorale-rhythm-optimal`: `audit/v5.3-critical-fixes` 기반 분기. 코랄 로짓 마스킹 강도 3단계 절제 실험(`mask OFF + repair` vs `mild mask + repair` vs `v3 mask + repair`)으로 리듬 `MGEval OA`와 대위법 위배의 파레토 최적점 탐색
4. `release/v5.3-candidate`: 위 브랜치들의 검증된 승리 조합만 통합 병합 및 전체 20곡(16마디) 최종 평가
