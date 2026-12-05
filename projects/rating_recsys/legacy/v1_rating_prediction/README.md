# Restaurant Rating Prediction V1 (Legacy)

[Korean](./README_KOR.md)

## GOAL

An archived V1 project that **predicts 1–5 star ratings** for user–restaurant pairs using DiningCode review text and ratings. It compares MF, DeepCoNN, and a Hybrid model under the same split and training rules to test whether review text improves rating prediction over ID-only models.

Active development continues in the [V2 two-stage recommendation system](../../README.md). V1 rating-prediction RMSE and V2 candidate Recall or ranking NDCG reflect different objectives and evaluation splits, so they are not directly comparable.

## Architecture

Each model predicts ratings from a different input: MF uses user and restaurant IDs, DeepCoNN uses documents built from past review text, and Hybrid combines both text and IDs. This differs from V2, which retrieves and reranks recommendation candidates.

```mermaid
flowchart TB
    A["Seoul & Gyeonggi review CSVs"] --> B["Extract first user–restaurant pairs<br/>Per-user random train/test split"]
    B --> C["Hold out validation from train<br/>Build user and restaurant docs from training reviews"]
    C --> D["Train MF, DeepCoNN, and Hybrid<br/>Select settings and epochs on validation"]
    D --> E["Refit on full train<br/>Model seeds 42, 43, 44"]
    E --> F["Predict test ratings<br/>Evaluate RMSE and MAE"]
```

This pipeline reflects the [revised comparison script](./run_v1_revision.py) and [comparison notebook](./diningcode_revision.ipynb). Earlier and archived notebooks use different splits and inputs; see [results/summary.md](./results/summary.md) for details.

## Data & Training

MF, DeepCoNN, and Hybrid were compared under identical inputs, splits, and validation selection rules.

- 19,297 raw rows from Seoul and Gyeonggi were deduplicated to 13,934 first user–restaurant pairs (5,205 users and 353 restaurants).
- Data was split randomly 80/20 per user (`split seed 42`). Out of 11,841 training rows, 2,392 were held out for validation. The test set contains 2,093 rows across 1,557 users with at least three reviews, restricted to restaurants seen in train.
- Hyperparameters and epochs were chosen on validation only, then refit on the full training set with model seeds 42, 43, and 44. All predictions are clipped to `[1, 5]`.
- Text documents use `kiwipiepy` lemmatized morphemes initialized from the full 2M Korean FastText vocabulary (OOV vectors matched to empirical FastText std), ordered newest-first with an 80-token per-review cap and `<SEP>` delimiters up to 550 tokens. Padded positions are masked before Conv1d max-pooling, each training row's own review is excluded from both user and restaurant documents (leave-one-out), DeepCoNN uses `CosineAnnealingLR` (`lr=3e-4 → 1e-6`, 6 epochs) to suppress end-of-epoch mean bias drift and seed variance, and aspect ratings (taste, price, service) are not used.
- Hybrid separates optimizer parameter groups for text and sparse ID embeddings, applying a dedicated ID learning rate and batch L2 penalty without global weight decay on unseen ID rows.

## Results

| Model | Test RMSE (seed mean ± std) | ΔRMSE vs MF (%) | Verdict |
|---|---:|---:|---|
| Global mean | 0.7422 | +0.0616 (+9.04%) | Higher error than MF (beyond margin of error) |
| User + item bias | 0.6772 | −0.0035 (−0.51%) | Lower error than MF (beyond margin of error) |
| MF | 0.6807 ± 0.0003 | — | Baseline |
| DeepCoNN | 0.6845 ± 0.0012 | +0.0038 (+0.56%) | Within margin of error of MF |
| Hybrid | 0.6833 ± 0.0016 | +0.0027 (+0.39%) | Within margin of error of MF |

Lower RMSE is better. Under this setup, both DeepCoNN and Hybrid are within the 95% paired bootstrap margin of error of MF on overall test RMSE, while the simpler user + item bias baseline remains lowest overall. Hybrid achieved lower validation RMSE (`0.6799`) and the lowest overall test MAE (`0.5112` vs MF `0.5172`), as well as the lowest test RMSE (`0.6937`) in the sparse 1–2 review history bucket.

These numbers come from a V1 per-user random split for rating prediction and are separate from V2's global time-split recommendation evaluation. Confidence intervals, MAE, breakdowns by user history length, component decompositions, and selected settings are recorded in [results/summary.md](./results/summary.md) and [results/metrics.json](./results/metrics.json).

## Usage

The steps below reproduce the archived V1 comparison. To run V2, follow the [V2 README](../../README.md). Run the revised comparison from this directory:

```bash
cd projects/rating_recsys/legacy/v1_rating_prediction
pip install -r requirements.txt
python run_v1_revision.py          # Full comparison (auto-resumes from checkpoint)
python run_v1_revision.py --smoke  # Fast invariant assertions and smoke check
```

The revised script uses `kiwipiepy` (no JDK required) and streams Korean FastText text vectors directly via `gzip` from `.cache/cc.ko.300.vec.gz` or `FASTTEXT_PATH` (no `gensim` required). JDK, `konlpy`, and `gensim` are only needed to rerun the original legacy notebook (`diningcode_analysis.ipynb`).

The recorded CPU run takes about 1 hour on 10 threads. Exact environment details and input hashes are saved in [results/run_config.json](./results/run_config.json).

The original crawler additionally requires Chrome and ChromeDriver. The archived MySQL loader reads credentials from `.env` (`cp .env.example .env`). Relative paths in archived notebooks (`crawled_data/`, `../..`) assume their original locations and must be adjusted before rerunning.

## Repository Structure

| Path | Contents |
|---|---|
| [run_v1_revision.py](./run_v1_revision.py) | Revised MF, DeepCoNN, and Hybrid comparison script with invariant assertions |
| [tune_deepconn_lr.py](./tune_deepconn_lr.py) | DeepCoNN-only learning rate, CosineAnnealingLR, and epoch tuning script |
| [diningcode_revision.ipynb](./diningcode_revision.ipynb) | Revised MF, DeepCoNN, and Hybrid comparison notebook |
| [results/](./results/) | Summary, metrics, predictions, input hashes, and run configuration |
| [diningcode_analysis.ipynb](./diningcode_analysis.ipynb) | Original preprocessing, MF, and DeepCoNN V1 notebook (legacy with leakage/init bugs) |
| [rating_extraction.ipynb](./rating_extraction.ipynb) | Original Selenium and BeautifulSoup crawler |
| [archive/](./archive/) | Legacy notebooks, checkpoint, predictions, and MySQL loader |
| [development.md](./development.md) | Contemporary development notes |
| [crawled_data/](./crawled_data/) | Raw regional crawl CSVs |
| [requirements.txt](./requirements.txt), [.env.example](./.env.example) | V1 dependencies and environment variable template |
