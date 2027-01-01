# TRM research 인계: 순열 거듭제곱에 필요한 attention 층 수

기준 시각 2027-01-01 19시 (UTC), 봉인 채점 3라운드까지 반영. 이 문서만 읽고 이어서 작업할 수 있게 썼다. 정의와 정리 설명은 `README.md`에 있다.

- 코드: PR [Raon1123/analysis_trm#16](https://github.com/Raon1123/analysis_trm/pull/16), 브랜치 `claude/determined-feynman-1iv1ru`, base `power-permutation-campaign`. 새 파일은 모두 `power_depth/` 안에 있고 기존 파일은 고치지 않았다.
- 결과 페이지(소유자만 볼 수 있음): https://claude.ai/artifact/BSbMH5QvUx7rMMY2pydpbP

## 1. 한 줄 결론

이름 바꾸기 대칭(relabelling symmetry)과 1차 합(first-order sums)을 가정한 softmax 트랜스포머에서 σ^k에 필요한 최소 층 수는 정확히 ⌈log₃(2k−1)⌉이고, 위치만 key로 쓰면 정확히 ⌈log₂ k⌉이다. 루프(가중치 공유)도 같은 수로 충분하다. **TRM이나 `transformers_baseline.py`는 이 대칭이 없으므로 정리의 대상이 아니다.**

## 2. 무엇이 어디까지 확인됐나

| 내용 | 상태 | 근거 |
|---|---|---|
| 3배 법칙, n ≥ 2k | Lean 4 증명, `sorry` 없음, 표준 공리만 | `lean/PowerDepth/Main.lean`: `tripling_law`, `tripling_law_softmax`, `reach` |
| 2배 법칙(위치 key), n ≥ k+2 | 위와 같음 | `doubling_law`, `doubling_law_softmax` |
| 블록 하나로 모든 k (k는 시작 벡터로 전달) | 위와 같음 | `tripling_upper`, `doubling_upper` |
| 네트워크 개수보다 많은 거듭제곱은 계산 못 함 | 위와 같음 | `loop_needs_bits` |
| 1층 하한, **대칭 가정 없음**: 3 ≤ k ≤ n이면 합의 값이 (n−k)!개 이상, 약 n·log₂n 비트 | 위와 같음, 고정소수점 가중치 | `OneLayer.lean`: `one_layer_threshold` |
| 작은 n 전수 확인 | 범위 안 불일치 0 | `exhaustive/` (n ≤ 16, n = 30), `reviews/` (다른 방법, n ≤ 8) |
| 대칭 네트워크 학습, 봉인 채점 1라운드 | **36개 중 33개 통과**, 6행 중 3행만 규칙 충족 | `sealed/PROTOCOL.md`, `sealed/RESULT.json` |
| 대칭 네트워크 학습, 봉인 채점 2라운드 | **36개 모두 통과**, 6행 모두 규칙 충족 | `sealed/PROTOCOL_R2.md`, `sealed/RESULT_R2.json` |
| 저장소 트랜스포머 학습 | 탐색: 한계를 **넘는다** | 4절 |
| 학습된 1층이 k = 3에 필요로 하는 폭, 봉인 채점 3라운드 | **예측 확인 안 됨**: n = 14, 18, 22는 맞고 n = 28은 빗나감(12칸 중 11칸 통과) | `width/RESULTS.md`, `sealed/PROTOCOL_R3.md`, `sealed/RESULT_R3.json` |

1라운드의 세부: 한계 바로 너머 18개는 모두 예측대로 실패했다. 한계에서는 18개 중 15개가 성공했다. 놓친 셋은 `symA` L=2 k=5 시드 2, `symA` L=3 k=14 시드 2, `posA` L=3 k=8 시드 0이다. 규칙은 봉인 데이터를 뽑기 전에 정했지만, 그때 36개 중 14개는 이미 학습이 끝나 있었다.

2라운드의 세부: 규칙, 새 시드(10, 11, 12), 학습 코드를 학습 전에 커밋했고(`83d4a50`), 새 봉인 데이터로 한 번만 채점했다. 한계의 18개는 여섯 데이터 모두 100%, 한계 너머 18개는 모두 실패했다. 인용할 때 함께 적을 것:
- 후보 하나는 학습 한 번이 아니라 **최대 8번 재시작하는 절차**(`train/train_r2b.py`)의 결과다. 한계의 18개 중 16개는 1번, `symA` L=2 k=5 시드 12는 2번, `symA` L=3 k=14 시드 11은 7번 만에 통과했다. 한계 너머 18개는 8번을 모두 썼다.
- 학습에 n = 144까지 섞었으므로 학습보다 큰 n으로의 일반화는 이 라운드의 근거가 아니다.
- 1라운드(33/36)를 대신하지 않는다. 둘을 나란히 적는다. 두 봉인 데이터 모두 공개됐으므로 다시 쓸 수 없다.
- 한계 너머의 실패는 이 절차가 답을 찾지 못했다는 뜻이다. 이 모델에 답이 없다는 근거는 Lean 정리다.

## 3. 논문에 쓸 때

**써도 되는 문장**
- "이름 바꾸기에 대칭이고 1차 합을 쓰는 softmax 트랜스포머에서, 임의의 MLP와 head 수에 대해 σ^k의 최소 층 수는 n ≥ 2k일 때 정확히 ⌈log₃(2k−1)⌉이다."
- "층이 하나면 대칭 가정 없이도 k ≥ 3에 토큰당 약 n·log₂n 비트가 필요하다."

**쓰면 안 되는 문장**
- "트랜스포머는 σ^k에 Ω(log k) 층이 필요하다." 대칭이 없으면 폭 약 4√n인 2층 네트워크가 σ^6을 계산한다(`counterexamples/two_layer_sqrt_width.py`, 9,660개 답 중 오류 0).
- "TRM 또는 n = 10 실험이 이 한계를 따른다." n = 10은 토큰 하나가 순열 전체를 담을 수 있는 크기다.
- "3배 도달은 새로운 발견이다." 이미 나와 있다: [2509.23178](https://arxiv.org/abs/2509.23178), [2510.19753](https://arxiv.org/abs/2510.19753). 검색 한 번으로 선행 연구를 찾지 못한 것은 임의 MLP에 대한 정확한 하한, 내용/위치 key 구분, 1층 하한이다.
- causal mask, RoPE, 거리 bias, 이름별 head가 있는 모델에 정리를 적용하는 문장(`counterexamples/order_information.py`).

**규칙 R-9** (`tools/state_iter_z_synthesis/packets.py`, "no Ω(log k) lower bound as a theorem")는 그대로 두었다. 일반 트랜스포머에 대해서는 여전히 옳다. 가정을 밝힌 위의 문장을 예외로 허용할지는 프로젝트가 정한다.

## 4. 저장소 트랜스포머 결과 (탐색, 위치 학습, 최종)

`transformers_baseline.py`, 최종 답만 학습, AdamW 1e-3, 배치 128. 새 n-cycle 1,024개로 검증했고 봉인 채점은 아니다.

| L | k | n / 폭 | 스텝 | 시드 | 맞은 답 | 순열 전체가 맞은 비율 |
|---|---|---|---|---|---|---|
| 1 | 2 | 24 / 128 | 3,000 | 3 | 100% × 3 | 100% |
| 1 | 3 | 24 / 128 | 3,000 | 3 | 28 / 31 / 25% | 0% |
| 1 | 3 | 24 / 128 | 10,000 | 1 | **89.5%** | 5% |
| 1 | 3 | 32 / 256 | 3,000 | 1 | 55% | 0% |
| 1 | 2 | 48 / 128 | 3,000 | 1 | 100% | 100% |
| 1 | 3 | 48 / 128 | 3,000 | 1 | 2.4% (우연 수준) | 0% |
| 2 | 5 | 24 / 128 | 10,000 | 1 | 100% | 100% |
| 2 | 6 | 24 / 128 | 10,000 | 1 | **97.5%** | 57% |

- **대칭 법칙의 한계를 넘는다.** 대칭 네트워크의 우연 상한은 n = 24에서 L=1 k=3이 5%, L=2 k=6이 7%다. 학습이 끝났을 때도 손실은 내려가는 중이었다.
- 정리와 모순은 아니다. 이 모델은 대칭이 없고, n = 24에서 1층 하한이 요구하는 비트(약 66)는 실수 128개에 들어간다.
- 남는 것은 속도 차이다. 한계의 k는 250스텝(L=1), 약 1,500스텝(L=2)에 끝나고, 한 칸 너머는 10,000스텝에도 완전하지 않다.
- **뒤의 폭 실험에서 갱신됨:** 학습률 3e-3, MLP 내부 폭 256으로 더 길게 학습하면 n = 24, 폭 128, k = 3이 시드 3개 중 2개에서 100%다(`width/RESULTS.md`).
- n = 48에서 k=3이 우연 수준인 것은 단서일 뿐이다(시드 1개, 3,000스텝). 느린 학습일 수 있다. **"실패"는 손실이 멈춘 뒤에만 판정해야 한다.**

대칭 네트워크 참고: 한계 너머에서는 답 후보들의 logit이 정확한 산술로 동점이라, 정답률은 반올림이 정한다. `symA_L3_k15_seed2`가 n = 32에서 33%로 우연 상한 25%를 넘은 것도 이 때문이다(후보 간 차이: float32 약 3e-3, float64 약 5e-12, logit 범위 15). 2라운드의 k=15가 n = 32 cycle에서 27~37%인 것도 같다. float64로 다시 계산하면 한계 너머의 모든 cycle 데이터에서 정답이 다른 후보를 1e-6보다 크게 앞선 답은 하나도 없다(`sealed/recheck_r2.py`).

## 5. 다음 작업 (우선순위 순)

1. **[GPU] n = 28 이상에서 1층 폭 실험을 잇기.** CPU 실험은 끝났다(`width/RESULTS.md`, 봉인 채점 `sealed/RESULT_R3.json`).
   - 학습된 1층이 k = 3에 필요로 한 폭은 n = 10, 12, 16, 20, 24에서 24, 24, 40, 48, 64다. k = 2는 16 이하로 충분했다. MLP를 4배로 키우거나 4배 길게 학습해도 k = 3의 경계는 그대로였다.
   - 이 결과를 본 뒤 맞춘 법칙(폭 ≈ 0.76·log₂(n!))을 새 n과 새 시드로 봉인 채점했다. n = 14, 18, 22는 맞고 **n = 28은 빗나가, 미리 정한 규칙으로는 확인되지 않았다.** n = 28에서는 k = 3 네트워크가 d = 60과 88 모두에서 하나도 성공하지 못했다.
   - 남은 질문: n = 28의 실패가 폭 때문인가, 학습 때문인가. d = 128, 192, 256을 추가하고, 학습률을 낮추거나 재시작을 허용한 방법과 비교한다. n = 24에서도 시드 하나가 d = 128까지 실패했다.
   - 실행: `python width/width.py --n 28 --d 128 --k 3 --seed 0 --out FILE.jsonl`. CPU용이다. GPU로 옮기려면 모델과 데이터를 device로 보내는 코드가 필요하다.
2. **L = 3, k = 14를 한 번에 학습하는 방법.** 2라운드는 재시작으로 해결했지만, 한 번의 시도가 수렴하는 비율은 여전히 낮다(2라운드 후보에서 시도 9번 중 3번). 폭 24, head 8은 개발 시드 3개 중 2개, 폭 16은 3개 중 1개가 수렴했다. 시드가 적어 우열은 모른다.
3. **2층 이상, 대칭 없는 하한.** 폭이 n^o(1)일 때 무엇이 남는지는 열린 문제다. 일반적인 하한은 회로 하한을 함의하므로 약속하지 않는다.
4. **PR #14(`provable_looped`)와의 관계 정리.** #14는 이진수 한 자리에 루프 하나를 쓰고 폭이 log n이다. 비트로 부호화한 이름은 대칭이 아니어서 이 하한의 대상이 아니다.

## 6. 다시 확인하는 방법

    cd power_depth/lean && lake exe cache get && lake build && lake env lean Axioms.lean   # Lean 4.37.1
    python power_depth/exhaustive/decide.py 16 5                                            # 약 20초
    python power_depth/sealed/recheck_r2.py                                                 # 2라운드 재계산(float64), 약 15분
    python power_depth/sealed/score_all_r3.py dry-run power_depth/sealed/opened_sealed_r3.npz power_depth/width/candidates_r3   # 3라운드 재계산, 1분 안쪽
    python power_depth/sealed/score_all.py dry-run power_depth/sealed/opened_sealed.npz     # 후보 8개 재계산, torch 필요, CPU로 몇 분

`sealed/`의 `PROTOCOL*.md`, `COMMITMENT*.json`, `CANDIDATES*.json`, `RESULT*.json`과 `train/candidates/`, `train/candidates_r2/`, `width/candidates_r3/`, `width/r3.txt`, `train/train_b.py`, `train/score.py`, `train/softnet.py`는 해시로 묶인 기록이다. 고치지 말고 새 파일을 옆에 추가한다.

## 7. 프로젝트에서 정할 것

- 위 GPU 실험에 쓸 장비와 순서(pos27 대기열과의 우선순위).
- R-9에 가정을 밝힌 예외를 둘지.
- 기존 Lean 프로젝트가 있다면 이 증명과 합칠지.
