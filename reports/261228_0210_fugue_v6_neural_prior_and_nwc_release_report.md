# [ 261228 0210 메인 워크스테이션 ] 푸가 V6 뉴럴 프라이어 A/B 평가, NWC 브랜치 통합 및 V5.3 Hugging Face 배포 보고서

## 1. 작업 개요

- 수행 목표:
  1. `exp/fugue-v6-neural-prior` 브랜치에서 `FugueV6Engine`에 `V5.3` 트랜스포머(`UnifiedTransformerV5`, `model_scale="small"`, RTX 5080 CUDA) 로짓 프라이어 혼합 기능 추가 및 20곡 32마디 A/B 절제 실험 수행
  2. `feature/fugue-v6-formal` 및 `exp/fugue-v6-neural-prior`를 `feature/nwc-user-tool`에 병합하여 NWC 2.75 전용 트랙 완성 (`main` 브랜치 `30b7c7a` 원본 보존)
  3. 감사 수정이 완료된 `V5.3` 가중치 4종(`.pt`, `.safetensors`, `.onnx`, `.pkl`) 및 `release_manifest.json`을 Hugging Face Hub(`chemahc94/like-bach-models`)에 업로드 (기존 `v4/*` 항목 및 로컬 `v5_backup_v51/`, `v5_backup_v52/` 보존)

---

## 2. 푸가 V6 뉴럴 프라이어 A/B 절제 실험 결과 (20곡, 32마디)

- 평가 문제지: `261221_2229_test_choral/` (`SONG1.nwc` ~ `SONG20.nwc`)
- 결과물 경로(`w=3.0`, `.nwc` 20곡): `261221_2229_test_choral/outputs_fugue_v6_neural_prior/`
- 방식: 제시부/중간진입/스트레토의 주제와 정격종지는 규칙 골격으로 보존하고, 대주제(`CS1`), 자유 대위선, 간주구 반주 및 속음 페달 상성부 음고 선택에 `V5.3` 중심화 로그확률 프라이어(`weight * log_softmax_centered`)를 가산함.

| 설정 (`neural_prior_weight`) | `P5` | `P8` | `VC` | `P5=P8=VC=0` 곡 | `HD` (`m2/M7`) | `AOR` | `CS` | `Ep` | `Str` | `scale_c` | `pce` | `Rule 대비 변동률` | `곡당 시간` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w=0.0` (Rule-only) | `0.25` | `0.70` | `0.10` | `7/20` | `1.53%` | `0.884` | `16.55` | `0.97` | `10.50` | `0.9391` | `3.0052` | `0.0%` | `0.022s` |
| `w=1.5` (Mild) | `0.30` | `0.40` | `0.05` | `9/20` | `1.71%` | `0.885` | `18.00` | `0.97` | `9.05` | `0.9369` | `3.0086` | `27.4%` | `0.799s` |
| `w=3.0` (채택) | `0.15` | `0.35` | `0.05` | `11/20` | `1.62%` | `0.885` | `16.85` | `0.97` | `11.15` | `0.9368` | `3.0005` | `37.7%` | `0.548s` |
| `w=6.0` (Strong) | `0.20` | `0.35` | `0.25` | `9/20` | `1.64%` | `0.885` | `14.10` | `0.97` | `9.45` | `0.9370` | `2.9781` | `44.7%` | `0.762s` |

핵심 분석:
- `w=3.0`에서 병행 5도(`0.25 -> 0.15`), 병행 8도(`0.70 -> 0.35`), 성부 교차(`0.10 -> 0.05`)가 모두 최저치로 내려갔고, `P5=P8=VC=0` 무결 곡이 `7/20 -> 11/20`으로 증가함.
- 동시에 규칙 골격 대비 음고 선택이 평균 `37.7%` 달라져(`SONG5` `67.1%`, `SONG16` `56.7%`), 대위법 골격(`AOR=0.885`, `Ep=0.97`, `Str=11.15`, `Ped=100%`)은 유지하면서 바흐 코퍼스 분포 기반의 선율 다양성이 확보됨.
- `w=6.0`에서는 `VC`가 `0.25`로 반등하고 `CS` 재사용이 `14.10`으로 감소하므로 `w=3.0`을 파레토 최적으로 채택함.
- `nwc_user_tool.py`는 가중치 파일 존재 시 `use_neural_prior=True, neural_prior_weight=3.0`을 사용하고, 가중치가 없는 환경(CI 등)에서는 자동으로 규칙 골격으로 폴백함.

---

## 3. `w=3.0` 곡별 주요 결과 및 청감 추천

- `SONG14`: `P5=0, P8=0, VC=0, HD=0.56%, diff=42.3%`
- `SONG19`: `P5=0, P8=0, VC=0, HD=0.84%, diff=26.7%`
- `SONG2` (원본 주제): `P5=0, P8=0, VC=0, HD=0.93%` (`w=0.0` `1.30%` 대비 개선), `diff=42.0%`
- `SONG5`: `P5=0, P8=0, VC=0, HD=1.02%, diff=67.1%`
- `SONG13`: `P5=0, P8=0, VC=0, HD=1.09%, diff=21.2%`
- `SONG11`: `P5=0, P8=0, VC=0, HD=1.11%, diff=33.1%`
- `SONG1`: `P5=0, P8=0, VC=0, HD=1.49%, diff=22.9%`

기타 `P5=P8=VC=0` 달성 곡: `SONG3`, `SONG6`, `SONG7`, `SONG8`.

참고: 재실행 시 미세한 부동소수점/CUDA 비결정성으로 `w=3.0` 평균 `HD`가 `1.62%`~`1.66%` 범위에서 관측됨 (`zero=11/20`, `P5=0.15`, `P8=0.35`, `VC=0.05` 동일).

---

## 4. 브랜치 병합 및 원격 동기화 상태

- `origin/main` (`30b7c7a`): 향후 독자 UI 개발 트랙으로 원본 그대로 보존 (변경 없음)
- `origin/feature/fugue-v6-formal`: 순수 규칙 골격 V6 + `P5/P8/VC` 보정기 + NWC 메뉴 연동 보존
- `origin/exp/fugue-v6-neural-prior`: `V5.3` 뉴럴 프라이어 혼합 및 A/B 평가 결과 보존
- `origin/feature/nwc-user-tool`: 위 승리 트랙(`release/v5.3-candidate` + `feature/fugue-v6-formal` + `exp/fugue-v6-neural-prior`) 병합 및 NWC 2.75 메뉴 재등록 완료

---

## 5. V5.3 Hugging Face Hub (`chemahc94/like-bach-models`) 업로드 내역

- `v5/fugue_model_v5.pt` (`45,576,552` bytes, SHA-256 `97e09c7f788f...`)
- `v5/fugue_model_v5.safetensors` (`45,523,112` bytes, SHA-256 `43154b2d6aa1...`)
- `v5/fugue_model_v5.onnx` (`45,686,482` bytes, SHA-256 `14c9d925dec1...`, 단일 파일 `dynamo=False`)
- `v5/fugue_vocab_v5.pkl` (`4,157` bytes, SHA-256 `92bacdd7587f...`)
- `release_manifest.json`: 기존 `v4/*` 해시 항목 유지, `v5/*` 해시 갱신 및 `v5_version: "v5.3-audit-fixes"` 기록
