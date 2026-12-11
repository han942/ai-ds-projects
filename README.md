# Anthony Han — AI & Data Science Portfolio

[한국어](./README_KOR.md) · [Projects Overview](./projects/README.md) · [Korean Project Index](./projects/README_KOR.md) · [Hackathon](./hackathon)

## GOAL

Build practical AI and data-science projects from data collection and preparation through modeling, evaluation, and delivery. This portfolio documents each project's goal, implementation, measured results, and limitations.

## Featured Projects

| Project | What I built | Stack | Result |
| --- | --- | --- | --- |
| **[Restaurant RecSys](./projects/rating_recsys)** | Two-stage DiningCode recommender combining item-item and LightGCN candidates via RRF with LightGBM LambdaRank reranking, benchmarked against review-text methods. | Python, PyTorch, LightGBM, PostgreSQL, Supabase, Playwright, MLflow, Streamlit | **88,554** interactions (time-split): behavioral baseline reaches **20.2%** test Recall@100; review-text methods have not consistently beat it. |
| **[News Simplification for Youth](./projects/NLP_Newspaper_CUAI)** | Korean news-simplification pipeline fine-tuning **[Gemma 3-1B](https://huggingface.co/google/gemma-3-1b-it)** with QLoRA on a ChatGPT API parallel corpus. | Python, PyTorch, Hugging Face, TRL, QLoRA | **2,340** outputs: SARI **58.80** vs. source-copy **46.46**; rare-noun **7.3% → 4.1%**, words per sentence **15.91 → 13.89** (automatic metrics; factual review needed). |
| **[Global Supermarket Analysis](./projects/Global_Supermarket_Analysis)** | End-to-end retail EDA, loss analysis, MySQL schema, business report, and interactive HTML dashboard. | Python, Pandas, NumPy, Seaborn, SciPy, MySQL, JavaScript | **51,290** transactions: discounts above 40% were **13.6%** of transactions but **68.2%** of total losses. |

## Hackathon

### [Campus Mate](./hackathon)

**Codex Community Hackathon — Seoul for Students** · 2026.08.16 · Team 10 · [Korean](./hackathon/README_KOR.md)

A campus lunch-mate matcher that turns class timetables into a matching signal. Four teammates who met on the morning of the event took the project from feature definition to deployment and presentation in one day.

- Finds overlapping lunch-hour gaps and ranks eligible students using shared interests and natural-language preferences.
- Uses rule-based availability and conflict checks; AI only reorders already eligible matches.
- **Stack:** React, TypeScript, Node.js, Express, PostgreSQL, Supabase, Docker Compose, OpenAI API
- **Links:** [Live site](https://campusmate.site) · [Demo video](https://github.com/han942/codex-hackerthon/blob/main/campusmate_demo.mov) · [Source code](https://github.com/han942/codex-hackerthon) · [Event page](https://codex-community-korea.skysplit.chatgpt.site/en/hackathon/seoul-2026)

## Studies & Competitions

### RecSys Study (`Study/RecSys/`)

- **Goal:** Reimplement core recommendation models from scratch to understand their mechanics.
- **Stack:** Python, PyTorch, NumPy
- **Dataset:** MovieLens 100K (`datafile/Recsys/ml-100k`)
- **Implementations:**
  - `matrixfactorization/` — biased matrix factorization
  - `SVD/` — SVD-based collaborative filtering
  - `multvae/` — Mult-VAE for implicit feedback
  - `deepCONN/` — DeepCoNN review-text CNN towers for rating prediction

### Dacon Competitions (`Dacon/`)

- **Goal:** Practice tabular modeling under leaderboard metrics through feature engineering, imputation strategy, and model selection.
- **Stack:** Python, Pandas, Scikit-learn, XGBoost, LightGBM
- **Notebooks:**
  - `Toss_CTR_prediction/` — click-through-rate prediction
  - `부동산 허위매물 분류 해커톤/` — fake real-estate listing classification
  - `스트레스 지수 예측 해커톤/` — stress-index regression and imputation ablations
  - `전기차 가격 예측 해커톤/` — EV price prediction ([retrospective](./Dacon/전기차%20가격%20예측%20해커톤/회고록.md))
  - `스마트 창고 출고 지연 해커톤/` — warehouse shipping-delay prediction
  - `흡연 여부 예측 해커톤/` — smoking-status classification

## More Projects

- **[Target E-commerce Analysis](./projects/Target_Ecommerce)** — exploratory analysis of Brazilian e-commerce orders.

## Repository Map

| Folder | What's inside |
| --- | --- |
| [`projects/`](./projects) | Main end-to-end projects: EDA and reporting, LLM fine-tuning, and recommender systems |
| [`hackathon/`](./hackathon) | Codex Community Hackathon write-up for a one-day team build |
| [`Study/`](./Study) | From-scratch implementations of recommender-system papers |
| [`Dacon/`](./Dacon) | Dacon competition and hackathon notebooks and submissions |
| [`SQL/`](./SQL) | Database schemas and ERDs backing the projects |
| [`datafile/`](./datafile) | Shared raw datasets referenced by the notebooks above |

## Contact

Anthony Han — [@han942](https://github.com/han942)

Repository: <https://github.com/han942/ai-ds-projects>
