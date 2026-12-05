# v1 재실험 결과: MF · DeepCoNN · Hybrid

[`run_v1_revision.py`](../run_v1_revision.py) 및 [`diningcode_revision.ipynb`](../diningcode_revision.ipynb) 실행 시 자동 생성된다. 이전 수치와의 관계는 아래에 기록했다.

## 조건

- 데이터: 서울 · 경기 크롤링 19,297행 → 중복 제거 13,934행 (사용자 5,205명, 식당 353곳, sparsity 99.24%)
- Split: 사용자별 80/20 (seed 42). Train 11,841 = inner 9,449 + validation 2,392. Test 2,093행 / 1,557명 (리뷰 3건 이상 사용자, train에 있는 식당)
- 선택은 validation으로만, test는 train 전체로 재학습한 뒤 1회 평가. 모든 예측은 [1, 5] clip
- 모델 seed [42, 43, 44]: 평균 ± 표준편차. 차이는 MF 대비 RMSE, paired bootstrap 95% 구간 (음수 = MF보다 낮음)
- 텍스트 문서: `kiwipiepy` 형태소(용언 원형화) + 한국어 FastText 전체 200만 어휘 초기화(OOV는 FastText 실측 std 맞춤), 최신순 리뷰당 최대 80토큰 + `<SEP>` 구분자(최대 550토큰), `<PAD>` 마스킹, 학습 행은 자기 리뷰 제외(leave-one-out). 맛 · 가격 · 응대 미사용

## 비교

| 모델 | Validation RMSE | Test RMSE | Test MAE | vs MF ΔRMSE [95% CI] |
|---|---:|---:|---:|---:|
| Global mean | 0.7246 | 0.7422 | 0.6230 | +0.0616 [+0.0469, +0.0765] |
| User+item bias | 0.6768 | 0.6772 | 0.5244 | -0.0035 [-0.0068, -0.0002] |
| MF | 0.6806 | 0.6807 ± 0.0003 | 0.5172 ± 0.0001 | – |
| DeepCoNN | 0.6927 | 0.6845 ± 0.0012 | 0.5274 ± 0.0011 | +0.0038 [-0.0034, +0.0109] |
| Hybrid | 0.6799 | 0.6833 ± 0.0016 | 0.5112 ± 0.0060 | +0.0027 [-0.0018, +0.0070] |

선택된 설정

- User+item bias: reg_user 3, reg_item 25
- MF: k 10, lr 0.01, reg 0.1, 28 epochs
- DeepCoNN: lr 0.0003, 6 epochs, CosineAnnealingLR(eta_min=1e-6), freeze_embedding=False, latent_activation=linear, filter_empty_user=False
- Hybrid: text lr 0.0003, 4 epochs, freeze_embedding=False, latent_activation=linear, ID k 10, ID lr 0.005, ID reg 0.2

## 사용자 train 이력 수별 Test RMSE (seed 평균 예측)

| 모델 | 1-2 | 3-9 | 10+ |
|---|---:|---:|---:|
| Global mean | 0.7468 | 0.7361 | 0.7526 |
| User+item bias | 0.6986 | 0.6789 | 0.6493 |
| MF | 0.6967 | 0.6838 | 0.6528 |
| DeepCoNN | 0.7003 | 0.6871 | 0.6535 |
| Hybrid | 0.6937 | 0.6853 | 0.6548 |
| 행 수 | 483 | 1151 | 459 |

## 내부 구성 분해 (seed 42 test 예측)

- DeepCoNN: `text_total` std=0.3119, dead_latent={'dead_user_rate': 0.0, 'dead_item_rate': 0.0}
- Hybrid: `text_total` std=0.1408, `id_total` std=0.2381 (`id_bias` std=0.2335, `id_interaction` std=0.0503), dead_latent={'dead_user_rate': 0.0, 'dead_item_rate': 0.0}

## 오차 원인 진단 (DeepCoNN이 User+item bias를 넘지 못한 이유)

- **텍스트 모델 자체는 정상 작동**: 리뷰 전체(절단 없음)를 쓰는 TF-IDF Ridge 선형 기준선(`0.6903`)보다 DeepCoNN(`0.6845`, 3-seed 평균 `0.6830`)이 뚜렷하게 낮고, ID·과거 평점 없이도 `corr(b_u)=0.8126`, `corr(b_i)=0.4383`을 복원한다.
- **사용자 채점 기준($b_u$) 편중**: 테스트 평점 분산 설명력($R^2$)은 `Item bias` 단독 `2.70%`, `User bias` 단독 `14.75%`, `User+item bias` `16.76%`로 전체 설명력의 약 88%가 사용자 개인의 숫자 채점 기준에서 나온다. 과거 평점 숫자를 입력으로 받지 못하는 텍스트 모델은 `User bias` 추정에서 구조적 손실이 발생한다(`User-text TF-IDF 0.7033` vs `User bias 0.6853`, `corr(b_u)` 0.8126 vs 0.9402).
- **잔차 신호 상한**: 전체 리뷰 TF-IDF로 잔차($y - (\mu + b_u + b_i)$)를 직접 예측해도 상관계수는 `+0.031~+0.034`, Bias 대비 RMSE 변화는 `−0.00024`(`0.67719 → 0.67695`)에 그쳐, 과거 리뷰 텍스트가 bias 바깥에서 추가로 설명할 수 있는 정보량 자체가 매우 작다(정답 리뷰 누수를 제거한 `DeepCoNN-no-target`의 한계, TransNets 2017과 일치).

## 이전 기록과의 관계

기존 README 수치(MF 0.7098, DeepCoNN v1 0.8045, Improved 0.5749)는 split · 입력 문서 · 선택 규칙이 달라 위 표와 비교하지 않는다. DeepCoNN v1(`diningcode_analysis.ipynb`)은 test 리뷰로 test 문서를 만들었고, Improved는 정답 리뷰가 입력 문서와 side feature에 들어 있었으며 test 기준으로 checkpoint를 골랐다. 이전 수정본(Okt + FastText 300k, OOV std=0.6, PAD 미마스킹, 단일 lr Hybrid)에서는 DeepCoNN 0.6949 ± 0.0021, Hybrid 0.6946 ± 0.0016이었고, 구현 결함 수정 후 고정 lr(3e-4, 4 epoch)에서는 DeepCoNN 0.6875 ± 0.0056(막판 예측 평균 편향 +0.08~+0.11 발생)이었다. 위 표는 DeepCoNN에 CosineAnnealingLR(lr=3e-4 → 1e-6, 6 epoch)을 추가해 막판 편향과 seed 분산을 억제한 최종 결과(고정 lr 대비 ΔRMSE −0.0030 [−0.0058, −0.0002])다. 원본 MF 설정 점검 결과는 `v1_mf_audit_metrics.json`에 있다 (고정 설정 test RMSE 0.7088, validation 튜닝 시 0.6848, user+item bias 0.6745).

## 파일

| 파일 | 내용 |
|---|---|
| `summary.md` | 이 문서 |
| `metrics.json` | 데이터 · split 통계, 비교표, 이력 구간별 RMSE, 내부 분해, 선택 과정 |
| `predictions_test.csv` | Test 행별 실제 평점과 모델 · seed별 예측 |
| `run_config.json` | 입력 파일 SHA-256, seed, 하이퍼파라미터, 실행 환경 |
| `v1_mf_audit_metrics.json` | 원본 MF 측정 점검 결과 (matfac 동작, 튜닝 부족, baseline) |
