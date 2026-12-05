# 식당 평점 예측 V1 (Legacy)

[English](./README.md)

## GOAL

DiningCode의 리뷰 텍스트와 평점을 활용해 사용자와 식당의 **1~5점 평점을 예측**하는 V1 실험 기록이다. MF, DeepCoNN, Hybrid 모델을 같은 조건에서 비교하며, 리뷰 텍스트가 ID 기반 모델보다 평점 예측을 개선하는지 확인한다.

현재 개발은 [V2 2-stage 추천 시스템](../../README_KOR.md)에서 이어가고 있다. V1의 평점 예측 RMSE와 V2의 후보 Recall, 추천 NDCG는 문제 정의와 평가 조건이 달라 직접 비교하지 않는다.

## Architecture

세 모델은 서로 다른 입력으로 평점을 예측한다. MF는 사용자와 식당 ID만 쓰고, DeepCoNN은 과거 리뷰 텍스트로 만든 문서를 쓰며, Hybrid는 텍스트와 ID를 함께 사용한다. 추천 후보를 검색하고 재정렬하는 V2와는 다른 구조다.

```mermaid
flowchart TB
    A["서울·경기 리뷰 CSV"] --> B["최초 사용자–식당 쌍 추출<br/>사용자별 train/test 랜덤 분할"]
    B --> C["Train 내부 validation 분리<br/>학습 리뷰로 사용자와 식당 문서 구성"]
    C --> D["MF, DeepCoNN, Hybrid 학습<br/>Validation으로 설정과 epoch 선택"]
    D --> E["Train 전체로 재학습<br/>모델 seed 42, 43, 44"]
    E --> F["Test 평점 예측<br/>RMSE와 MAE 평가"]
```

위 흐름은 [수정된 비교 스크립트](./run_v1_revision.py)와 [비교 notebook](./diningcode_revision.ipynb) 기준이다. 원본과 archive notebook은 분할과 입력 조건이 다르므로, 차이는 [결과 요약](./results/summary.md)을 참고한다.

## Data & Training

MF, DeepCoNN, Hybrid는 같은 입력과 분할, validation 선택 규칙으로 비교했다.

- 서울과 경기 원본 리뷰 19,297행에서 사용자와 식당별 첫 리뷰만 남겨 13,934행(사용자 5,205명, 식당 353곳)을 만들었다.
- 사용자별로 80/20 비율의 랜덤 분할을 적용했다(`split seed 42`). Train 11,841행 가운데 2,392행을 validation으로 떼어 냈고, test는 리뷰가 3건 이상이면서 train에 등장한 식당을 평가한 사용자 1,557명의 2,093행으로 구성했다.
- 하이퍼파라미터와 epoch는 validation 결과로만 고른 뒤, train 전체로 모델 seed 42, 43, 44를 다시 학습했다. 모든 예측값은 `[1, 5]` 범위로 clip한다.
- 텍스트 문서는 `kiwipiepy` 형태소(용언 원형화)와 한국어 FastText 전체 200만 어휘로 초기화하며(OOV는 FastText 실측 표준편차 맞춤), 학습 이력 리뷰를 최신순으로 정렬해 리뷰당 최대 80토큰, 리뷰 간 `<SEP>` 구분자를 넣어 최대 550토큰으로 구성했다. Conv1d 이후 `<PAD>` 위치를 마스킹했고, 학습 행 본인의 리뷰는 사용자 문서와 식당 문서 양쪽에서 제외했다. DeepCoNN은 `CosineAnnealingLR`(`lr=3e-4 → 1e-6`, 6 epoch)으로 막판 예측 평균 편향과 seed 분산을 억제했다. 맛, 가격, 응대 세부 평가는 입력으로 쓰지 않았다.
- Hybrid는 텍스트와 ID 파라미터의 optimizer 그룹을 분리해 sparse ID 임베딩에 전역 weight decay 대신 별도 학습률과 배치 L2 정규화를 적용했다.

## Results

| 모델 | Test RMSE (seed 평균 ± 표준편차) | MF 대비 ΔRMSE (%) | 판단 |
|---|---:|---:|---|
| Global mean | 0.7422 | +0.0616 (+9.04%) | MF보다 오차가 크다 (오차 범위를 넘는다) |
| User + item bias | 0.6772 | −0.0035 (−0.51%) | MF보다 오차가 작다 (오차 범위를 넘는다) |
| MF | 0.6807 ± 0.0003 | — | 기준 모델 |
| DeepCoNN | 0.6845 ± 0.0012 | +0.0038 (+0.56%) | MF와 차이가 오차 범위 안이다 |
| Hybrid | 0.6833 ± 0.0016 | +0.0027 (+0.39%) | MF와 차이가 오차 범위 안이다 |

RMSE는 낮을수록 좋다. 이 조건에서는 DeepCoNN과 Hybrid 모두 MF와의 RMSE 차이가 95% paired bootstrap 오차 범위 안에 있었고, 단순한 User + item bias가 가장 낮은 RMSE를 기록했다. 다만 Hybrid는 validation RMSE(`0.6799`)와 test MAE(`0.5112`)에서 MF(`0.6806`, `0.5172`)보다 낮았고, 이력이 적은 1–2건 사용자 구간에서도 가장 낮은 test RMSE(`0.6937`)를 보였다.

이 결과는 사용자별 랜덤 분할을 쓴 V1 평점 예측 비교이므로, 전역 날짜 분할을 쓰는 V2 추천 평가와는 별개로 봐야 한다. 신뢰구간 값과 MAE, 사용자 이력 구간별 결과, 내부 구성 분해, 선택한 설정은 [결과 요약](./results/summary.md)과 [metrics.json](./results/metrics.json)에 정리되어 있다.

## Usage

아래 안내는 보존된 V1 실험을 다시 실행할 때 사용한다. V2를 실행하려면 [V2 README](../../README_KOR.md)를 참고한다. 수정된 비교 실험은 이 폴더에서 실행한다.

```bash
cd projects/rating_recsys/legacy/v1_rating_prediction
pip install -r requirements.txt
python run_v1_revision.py          # 전체 재실험 (체크포인트 자동 이어하기 지원)
python run_v1_revision.py --smoke  # 구현 불변식과 파이프라인 빠른 검증
```

수정된 스크립트는 `kiwipiepy`를 쓰므로 JDK가 필요 없고, 한국어 FastText 텍스트 vector(`.cache/cc.ko.300.vec.gz` 또는 `FASTTEXT_PATH` 환경 변수)를 `gzip`으로 직접 읽는다(`gensim` 불필요). 원본 notebook(`diningcode_analysis.ipynb`)을 실행할 때만 JDK와 `konlpy`, `gensim`이 필요하다.

기록된 CPU 실행 시간은 10스레드 기준 약 1시간이며, 실행 당시의 환경 정보와 입력 파일 hash는 [results/run_config.json](./results/run_config.json)에 남아 있다.

원본 크롤러를 실행하려면 Chrome과 ChromeDriver가 추가로 필요하다. Archive의 MySQL 적재 코드는 `.env`에서 접속 정보를 읽으므로 실행 전에 `cp .env.example .env`로 설정 파일을 만든다. Archive notebook 안의 상대 경로(`crawled_data/`, `../..`)는 옮기기 전 위치 기준이므로 다시 실행하려면 경로를 수정해야 한다.

## Repository Structure

| 경로 | 내용 |
|---|---|
| [run_v1_revision.py](./run_v1_revision.py) | 수정된 MF, DeepCoNN, Hybrid 비교 재실험 스크립트 (불변식 검증 포함) |
| [tune_deepconn_lr.py](./tune_deepconn_lr.py) | DeepCoNN 단독 학습률 · CosineAnnealingLR · epoch 튜닝 스크립트 |
| [diningcode_revision.ipynb](./diningcode_revision.ipynb) | 수정된 MF, DeepCoNN, Hybrid 비교 실험 notebook |
| [results/](./results/) | 결과 요약, 지표, 예측값, 입력 hash, 실행 설정 |
| [diningcode_analysis.ipynb](./diningcode_analysis.ipynb) | 원본 전처리, MF, DeepCoNN V1 notebook (누수·초기화 오류 포함 legacy) |
| [rating_extraction.ipynb](./rating_extraction.ipynb) | 원본 Selenium과 BeautifulSoup 크롤러 |
| [archive/](./archive/) | 이전 notebook, checkpoint, 예측 결과, MySQL 적재 코드 |
| [development.md](./development.md) | 당시 개발 기록 |
| [crawled_data/](./crawled_data/) | 지역별로 수집한 원본 CSV |
| [requirements.txt](./requirements.txt), [.env.example](./.env.example) | V1 의존성 목록과 환경 변수 예시 |
