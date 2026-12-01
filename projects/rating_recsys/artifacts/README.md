# 실험 파일

실험이 읽고 쓰는 파일을 모아 둔 폴더다. 용량이 크거나 리뷰 원문이 들어 있어 대부분 Git에 올리지 않는다.

## 구성

실험 결과는 다섯 폴더에 나뉜다. `<run_id>`는 `UTC 실행 시각-snapshot ID 앞 8자` 형식이다.

| 경로 | 내용 | 만드는 명령 |
|---|---|---|
| `snapshots/` | 실험에 쓰는 고정 데이터다. `<snapshot_id>.jsonl`은 방문 기록, `<snapshot_id>.reviews.jsonl`은 리뷰 본문이다 | `rating-recsys-experiment` (`--snapshot` 없이 실행하면 DB를 읽어 저장한다) |
| `prepared/<snapshot_id>/` | 후보와 feature 배열을 저장한 캐시다. 조건이 같으면 다시 만들지 않는다 | `rating-recsys-experiment`, `rating-recsys-prepare` |
| `runs/<run_id>/` | 기준 모델(C5 → LambdaRank)의 실행 결과다 | `rating-recsys-experiment` |
| `comparisons/<방법>/<run_id>/` | 방법별 비교 실험의 결과다 | `rating-recsys-compare`와 방법별 CLI |
| `diagnostics/` | 저장된 결과를 다시 계산한 점검과 데이터 조사다. `text_data/`에 리뷰 텍스트 조사 결과가 있다 | `scripts/`의 스크립트 |

나머지는 여러 실험이 함께 쓰는 캐시와 모델이다.

| 경로 | 내용 |
|---|---|
| `e5_review_embedding_cache.sqlite` | 사용자와 식당 프로필의 E5 임베딩 (재정렬 feature, Two-Tower) |
| `e5_review_blocks_cache.sqlite` | 리뷰 블록의 E5 임베딩. 리뷰 Transformer가 만들고, RLMRec과 다중 벡터, 텍스트 그래프 실험은 그 실행의 checkpoint에 저장된 임베딩을 다시 쓴다 |
| `e5_opinion_embedding_cache.sqlite` | 추출한 의견의 E5 임베딩 (속성 채널) |
| `review_embedding_cache.sqlite`, `nemotron_review_embedding_cache.sqlite` | OpenRouter 임베딩 모델(Liquid, Nemotron)의 캐시 |
| `tokenizers/` | 입력 길이를 세는 tokenizer |
| `local_models/` | 고정한 revision의 E5 모델 |
| `rqvae_e5_model/`, `rqvae_review_embeddings/`, `rqvae_all_db_embeddings/` | RQ-VAE 실험의 E5 모델과 리뷰별 임베딩 |
| `mlflow.db` | MLflow 기록. 지표와 설정만 담고, 파일은 `runs/`에 있다 |

캐시와 모델은 폴더로 묶지 않고 지금 위치에 둔다. 완료된 실행의 `manifest.json`이 캐시의 절대 경로를 기록하고, 이후 실험이 그 경로로 캐시를 다시 읽기 때문이다.

## 실행 폴더의 파일

| 파일 | 내용 |
|---|---|
| `report.md` | 요약, 조건, 결과, 해석, 재현 명령 |
| `manifest.json` | 조건, 데이터 구간, 실행 환경 |
| `metrics.json` | 리포트에 쓴 모든 수치 |
| `queries_*.jsonl`, `recommendations_*.jsonl` | 사용자별 정답과 추천 목록 (`runs/`) |
| `candidates_test.jsonl` | 사용자별 후보 (`comparisons/`) |
| `model.txt`, `*.pt` | 학습한 모델 |

## Git에 올리는 파일

리포트가 근거로 삼는 실행 리포트만 올린다.

- [기준 모델 실행](./runs/20261004T125314601899Z-e7896add/report.md)
- [DeepCoNN 후보 비교](./comparisons/deepconn/20260930T111734850000Z-e7896add/report.md)

다른 실행의 요약은 [reports/](../reports/README.md)에 있다.

## 다른 컴퓨터에서 준비하기

| 대상 | 방법 |
|---|---|
| `snapshots/` | 원래 컴퓨터에서 복사한다. DB에서 새로 만들면 DB가 바뀐 만큼 snapshot ID가 달라진다 |
| `prepared/` | 복사하지 않아도 된다. 첫 실행 때 다시 만든다 |
| `runs/`, `comparisons/` | 저장된 결과를 다시 계산하려면 복사하고, 아니면 명령을 다시 실행한다 |
| 임베딩 캐시 | 복사한다. 없으면 로컬 E5 추론으로 다시 만들며, 프로필 캐시 기준 CPU에서 약 60분 걸린다 |
| 모델 | `local_models/`는 복사한다. 코드는 E5를 내려받지 않고, 없으면 오류를 낸다. `tokenizers/`는 이 폴더에서 다시 만든다. RQ-VAE만 `--download-model`을 붙이면 `rqvae_e5_model/`에 내려받는다 |

2026-10-06 이전의 실행 파일은 ZIP으로 묶어 `archive/`에 두었다. 리포트가 `bm25.zip`, `detailed_reports.zip`처럼 적은 파일이 여기에 있으며, 묶은 컴퓨터에만 있다.

```bash
python -m zipfile -l artifacts/archive/20261006_category_overviews/detailed_reports.zip
python -m zipfile -e artifacts/archive/20261006_report_cleanup/bm25.zip .
```
