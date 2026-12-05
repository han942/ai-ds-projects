"""V1 Rating Prediction Comparison: Global Mean, Bias, MF, DeepCoNN, Hybrid.

Fixes all identified DeepCoNN & Hybrid implementation issues from the earlier
v1 revision while keeping the exact same dataset (13,934 rows) and exact same
per-user 80/20 split (train=11,841, inner=9,449, val=2,392, test=2,093) so
every metric is directly comparable:

1. Pretrained FastText (full 2M scan of cc.ko.300.vec.gz) + kiwipiepy lemma
   tokenization (VV/VA/VX/VCP/VCN -> +다), with OOV vectors initialized to the
   empirical FastText element-wise std (~0.11) instead of N(0, 0.6).
2. Conv1d + MaxPool <PAD> masking (masked_fill(~mask, 0.0)) so padded positions
   never leak Conv1d bias into max-pooling and empty documents pool cleanly to 0.
3. Chronological (newest-first) document construction with per-review token cap
   (MAX_REVIEW_LENGTH=80), <SEP> boundary token, blank review filtering, and
   strict leave-one-out exclusion during training (no leakage).
4. Clean FM layer: fm_linear(..., bias=False) (no duplicate bias with
   global_bias), small symmetric fm_V init U[-0.05, 0.05], exact second-order
   FM equation, and dead-latent diagnostics.
5. Controlled validation selection (inner -> val only): tests freeze_embedding
   (True/False), latent_activation (relu/linear), and learning rate; Hybrid
   uses separate optimizer parameter groups for sparse ID embeddings (no global
   weight decay on unseen users, explicit batch L2 penalty, tuned id_lr/id_reg).
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import pickle
import platform
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from kiwipiepy import Kiwi
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / ".cache"
CACHE_DIR.mkdir(exist_ok=True)

SOURCE_FILES = [
    ("crawled_data/diningcode_data_crawling_seoul_20260125_1542.csv", dt.date(2026, 1, 25)),
    ("crawled_data/diningcode_data_crawling_gyeonggi_20260322_1244.csv", dt.date(2026, 3, 22)),
]

FASTTEXT_PATH = Path(os.environ.get("FASTTEXT_PATH", CACHE_DIR / "cc.ko.300.vec.gz"))

SPLIT_SEED = 42
SEEDS = [42, 43, 44]
PAD_ID = 0
UNK_ID = 1
SEP_ID = 2

MAX_VOCAB_SIZE = 20000
MAX_DOC_LENGTH = 550
MAX_REVIEW_LENGTH = 80
EMBED_DIM = 300
PRED_TAGS = {"VV", "VA", "VX", "VCP", "VCN"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clip_rating(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), 1.0, 5.0)


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, dtype=np.float64) - np.asarray(p, dtype=np.float64)) ** 2)))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y, dtype=np.float64) - np.asarray(p, dtype=np.float64))))


def paired_bootstrap_diff(
    y: np.ndarray, preds_a: np.ndarray, preds_b: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    y = np.asarray(y, dtype=np.float64)
    ea = (np.asarray(preds_a, dtype=np.float64) - y) ** 2
    eb = (np.asarray(preds_b, dtype=np.float64) - y) ** 2

    def stat(idx: np.ndarray) -> float:
        return float(np.sqrt(ea[:, idx].mean(1)).mean() - np.sqrt(eb[:, idx].mean(1)).mean())

    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.integers(0, len(y), len(y))) for _ in range(n_boot)])
    return stat(np.arange(len(y))), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def parse_review_date(raw_date: str, crawl_date: dt.date) -> int:
    s = str(raw_date).strip()
    m = re.match(r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일", s)
    if m:
        return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).toordinal()
    m = re.match(r"(\d{1,2})월\s*(\d{1,2})일", s)
    if m:
        month, day = int(m.group(1)), int(m.group(2))
        year = crawl_date.year
        candidate = dt.date(year, month, day)
        if candidate > crawl_date:
            candidate = dt.date(year - 1, month, day)
        return candidate.toordinal()
    if "어제" in s:
        return (crawl_date - dt.timedelta(days=1)).toordinal()
    m = re.match(r"(\d+)일\s*전", s)
    if m:
        return (crawl_date - dt.timedelta(days=int(m.group(1)))).toordinal()
    if "시간 전" in s or "분 전" in s or "오늘" in s:
        return crawl_date.toordinal()
    return 0


def load_and_split_data():
    raw_rows = []
    for rel_path, crawl_date in SOURCE_FILES:
        with open(HERE / rel_path, encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                row.pop("", None)
                row.pop("Unnamed: 0", None)
                row["_crawl_date"] = crawl_date
                raw_rows.append(row)

    n_raw = len(raw_rows)
    seen_full = set()
    seen_pair = set()
    n_dedup = 0
    n_dup_pairs = 0
    data = []

    for orig_idx, row in enumerate(raw_rows):
        crawl_date = row["_crawl_date"]
        daco = 1 if "다코미식가" in row["user_name"] else 0
        un = row["user_name"].replace("다코미식가", "").replace("\r\n", "").replace("\n", "")
        rating = float(row["user_rating"].replace("점", ""))
        review = row["user_query"].replace("...더보기\n", "")
        item = row["item_name"]

        row_c = {k: v for k, v in row.items() if k != "_crawl_date"}
        row_c.update(daco_gourmand=daco, user_name=un, user_rating=rating, user_query=review)
        key_full = tuple(sorted(row_c.items()))
        if key_full in seen_full:
            continue
        seen_full.add(key_full)
        n_dedup += 1

        if (un, item) in seen_pair:
            n_dup_pairs += 1
            continue
        seen_pair.add((un, item))

        data.append(
            {
                "orig_idx": orig_idx,
                "user_name": un,
                "item_name": item,
                "rating": rating,
                "review": review,
                "date_ord": parse_review_date(row["date"], crawl_date),
            }
        )

    u_ids = LabelEncoder().fit_transform([r["user_name"] for r in data])
    i_ids = LabelEncoder().fit_transform([r["item_name"] for r in data])
    for r, u, i in zip(data, u_ids, i_ids):
        r["user_id"] = int(u)
        r["item_id"] = int(i)

    n_users = len(set(r["user_id"] for r in data))
    n_items = len(set(r["item_id"] for r in data))

    data_stats = {
        "raw_rows": n_raw,
        "after_drop_duplicates": n_dedup,
        "duplicate_user_item_pairs_removed": n_dup_pairs,
        "final_rows": len(data),
        "users": n_users,
        "items": n_items,
        "sparsity": round(1.0 - len(data) / (n_users * n_items), 4),
    }

    # Exact pandas groupby('user_id').sample(...) order & RNG reproduction
    def groupby_sample(rows_list, key, frac=None, n=None, seed=SPLIT_SEED):
        groups = collections.defaultdict(list)
        for pos, r in enumerate(rows_list):
            groups[r[key]].append(pos)
        rs = np.random.RandomState(seed)
        sampled = []
        chosen_pos = set()
        for k in sorted(groups):
            g = groups[k]
            sz = int(round(frac * len(g))) if frac is not None else n
            for c in rs.choice(len(g), size=sz, replace=False):
                p = g[c]
                sampled.append(rows_list[p])
                chosen_pos.add(p)
        rest = [rows_list[p] for p in range(len(rows_list)) if p not in chosen_pos]
        return sampled, rest

    train, test = groupby_sample(data, "user_id", frac=0.8, seed=SPLIT_SEED)
    tr_cnt = collections.Counter(r["user_id"] for r in train)
    elig = [r for r in train if tr_cnt[r["user_id"]] >= 2]
    val_raw, _ = groupby_sample(elig, "user_id", n=1, seed=SPLIT_SEED)
    val_idx = {r["orig_idx"] for r in val_raw}
    inner = [r for r in train if r["orig_idx"] not in val_idx]

    inner_u = {r["user_id"] for r in inner}
    inner_i = {r["item_id"] for r in inner}
    val = [r for r in val_raw if r["user_id"] in inner_u and r["item_id"] in inner_i]

    tr_u = {r["user_id"] for r in train}
    tr_i = {r["item_id"] for r in train}
    test_eval = [r for r in test if r["user_id"] in tr_u and r["item_id"] in tr_i]

    assert not ({r["orig_idx"] for r in train} & {r["orig_idx"] for r in test})
    assert not ({r["orig_idx"] for r in inner} & {r["orig_idx"] for r in val})

    total_u_cnt = collections.Counter(r["user_id"] for r in data)
    split_stats = {
        "train": len(train),
        "inner_train": len(inner),
        "validation": len(val),
        "test": len(test),
        "test_evaluated": len(test_eval),
        "test_users": len({r["user_id"] for r in test_eval}),
        "single_review_users_not_tested": sum(1 for c in total_u_cnt.values() if c == 1),
        "two_review_users_not_tested": sum(1 for c in total_u_cnt.values() if c == 2),
    }

    return data, train, inner, val, test_eval, n_users, n_items, data_stats, split_stats


# ---------------------------------------------------------------------------
# Baselines & Matrix Factorization
# ---------------------------------------------------------------------------


def fit_bias(rows, n_users: int, n_items: int, reg_u: float, reg_i: float, iters: int = 15):
    u = np.array([r["user_id"] for r in rows], dtype=np.int64)
    i = np.array([r["item_id"] for r in rows], dtype=np.int64)
    y = np.array([r["rating"] for r in rows], dtype=np.float64)
    mu = float(y.mean())
    b_u = np.zeros(n_users, dtype=np.float64)
    b_i = np.zeros(n_items, dtype=np.float64)
    u_cnt = np.bincount(u, minlength=n_users)
    i_cnt = np.bincount(i, minlength=n_items)
    for _ in range(iters):
        res_i = y - mu - b_u[u]
        b_i = np.bincount(i, weights=res_i, minlength=n_items) / (i_cnt + reg_i)
        res_u = y - mu - b_i[i]
        b_u = np.bincount(u, weights=res_u, minlength=n_users) / (u_cnt + reg_u)

    def predict(eval_rows):
        eu = np.array([r["user_id"] for r in eval_rows], dtype=np.int64)
        ei = np.array([r["item_id"] for r in eval_rows], dtype=np.int64)
        return clip_rating(mu + b_u[eu] + b_i[ei])

    return predict


class MF:
    def __init__(self, rows, n_users: int, n_items: int, k: int, lr: float, reg: float, seed: int):
        self.k, self.lr, self.reg = k, lr, reg
        self.rng = np.random.default_rng(seed)
        self.u = np.array([r["user_id"] for r in rows], dtype=np.int64)
        self.i = np.array([r["item_id"] for r in rows], dtype=np.int64)
        self.r = np.array([r["rating"] for r in rows], dtype=np.float64)
        self.mu = float(self.r.mean())
        self.P = self.rng.normal(0.0, 0.1, (n_users, k))
        self.Q = self.rng.normal(0.0, 0.1, (n_items, k))
        self.bu = np.zeros(n_users, dtype=np.float64)
        self.bi = np.zeros(n_items, dtype=np.float64)

    def run_epoch(self) -> None:
        P, Q, bu, bi, lr, reg, mu = self.P, self.Q, self.bu, self.bi, self.lr, self.reg, self.mu
        u_arr, i_arr, r_arr = self.u, self.i, self.r
        for t in self.rng.permutation(len(r_arr)):
            u, i = u_arr[t], i_arr[t]
            e = r_arr[t] - (mu + bu[u] + bi[i] + float(P[u] @ Q[i]))
            pu_old = P[u].copy()
            # Match original sequential update P[u] then Q[i] using updated P[u]
            P[u] += lr * (e * Q[i] - reg * pu_old)
            Q[i] += lr * (e * P[u] - reg * Q[i])
            bu[u] += lr * (e - reg * bu[u])
            bi[i] += lr * (e - reg * bi[i])

    def predict(self, eval_rows, clip_output: bool = True) -> np.ndarray:
        u = np.array([r["user_id"] for r in eval_rows], dtype=np.int64)
        i = np.array([r["item_id"] for r in eval_rows], dtype=np.int64)
        p = self.mu + self.bu[u] + self.bi[i] + np.einsum("nk,nk->n", self.P[u], self.Q[i])
        return clip_rating(p) if clip_output else p

    def train_rmse(self) -> float:
        p = self.mu + self.bu[self.u] + self.bi[self.i] + np.einsum("nk,nk->n", self.P[self.u], self.Q[self.i])
        return rmse(self.r, p)


# ---------------------------------------------------------------------------
# Text Processing, Vocab, Documents, and Pretrained FastText
# ---------------------------------------------------------------------------


def tokenize_corpus(data) -> dict[int, list[str]]:
    texts_joined = "\x1e".join(r["review"] for r in data)
    tok_key = hashlib.sha256(texts_joined.encode("utf-8")).hexdigest()[:16]
    tok_path = CACHE_DIR / f"kiwi_lemma_tokens_{tok_key}.pkl"
    if tok_path.exists():
        print(f"Loaded Kiwi token cache: {tok_path.name}", flush=True)
        return pickle.loads(tok_path.read_bytes())

    t0 = time.time()
    kiwi = Kiwi(num_workers=-1)
    stripped = [r["review"].strip() for r in data]
    tokens: dict[int, list[str]] = {}
    for r, res in zip(data, kiwi.tokenize(stripped)):
        if not r["review"].strip():
            tokens[r["orig_idx"]] = []
        else:
            tokens[r["orig_idx"]] = [
                (tok.form + "다") if tok.tag in PRED_TAGS else tok.form for tok in res
            ]
    tok_path.write_bytes(pickle.dumps(tokens))
    print(f"Tokenized {len(tokens)} reviews with kiwipiepy in {time.time() - t0:.1f}s", flush=True)
    return tokens


def load_fasttext_subset(all_tokens: dict[int, list[str]]) -> dict[str, np.ndarray]:
    """Load all FastText vectors matching any token in the corpus (full 2M scan).

    This only caches a subset mirror of the external pretrained FastText file
    for fast reload; vocabularies are still built strictly per split (inner/train).
    """
    unique_words = sorted({tok for toks in all_tokens.values() for tok in toks})
    key = hashlib.sha256(
        f"{FASTTEXT_PATH.name}:{len(unique_words)}:{unique_words[:50]}".encode("utf-8")
    ).hexdigest()[:16]
    cache_path = CACHE_DIR / f"fasttext_full2m_subset_{key}.pkl"
    if cache_path.exists():
        print(f"Loaded FastText subset cache: {cache_path.name}", flush=True)
        return pickle.loads(cache_path.read_bytes())

    word_set = set(unique_words)
    ft_map: dict[str, np.ndarray] = {}
    t0 = time.time()
    with gzip.open(FASTTEXT_PATH, "rt", encoding="utf-8", errors="replace") as fh:
        fh.readline()
        for line in fh:
            w, _, rest = line.partition(" ")
            if w in word_set and w not in ft_map:
                vec = np.fromstring(rest, dtype=np.float32, sep=" ")
                if vec.shape == (EMBED_DIM,):
                    ft_map[w] = vec
    cache_path.write_bytes(pickle.dumps(ft_map))
    print(
        f"Scanned full FastText ({FASTTEXT_PATH.name}) in {time.time() - t0:.1f}s: "
        f"matched {len(ft_map)}/{len(word_set)} ({len(ft_map)/max(len(word_set),1):.1%})",
        flush=True,
    )
    return ft_map


def build_vocab(history, tokens: dict[int, list[str]]) -> dict[str, int]:
    counts = collections.Counter(t for r in history for t in tokens[r["orig_idx"]])
    vocab = {"<PAD>": PAD_ID, "<UNK>": UNK_ID, "<SEP>": SEP_ID}
    for w, _ in counts.most_common(MAX_VOCAB_SIZE - 3):
        vocab[w] = len(vocab)
    return vocab


def build_docs(
    history,
    rows,
    vocab: dict[str, int],
    tokens: dict[int, list[str]],
    key: str,
    leave_one_out: bool,
) -> tuple[np.ndarray, int]:
    """Build newest-first review documents with per-review cap and <SEP> boundaries."""
    groups: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    for r in history:
        groups[r[key]].append((r["date_ord"], r["orig_idx"]))
    # Newest first, tie-broken deterministically by orig_idx descending
    ordered_groups = {
        k: [oid for _, oid in sorted(v, key=lambda x: (x[0], x[1]), reverse=True)]
        for k, v in groups.items()
    }
    enc = {
        r["orig_idx"]: [vocab.get(t, UNK_ID) for t in tokens[r["orig_idx"]][:MAX_REVIEW_LENGTH]]
        for r in history
    }

    out = np.zeros((len(rows), MAX_DOC_LENGTH), dtype=np.int64)
    n_empty = 0
    for n, r in enumerate(rows):
        ridx = r["orig_idx"]
        k = r[key]
        seq: list[int] = []
        for h in ordered_groups.get(k, []):
            if leave_one_out and h == ridx:
                continue
            toks = enc[h]
            if not toks:
                continue
            if seq:
                seq.append(SEP_ID)
            seq.extend(toks)
            if len(seq) >= MAX_DOC_LENGTH:
                break
        seq = seq[:MAX_DOC_LENGTH]
        if seq:
            out[n, : len(seq)] = seq
        else:
            n_empty += 1
    return out, n_empty


def unk_ratio(docs: np.ndarray) -> float:
    content = docs[(docs != PAD_ID) & (docs != SEP_ID)]
    return float((content == UNK_ID).mean()) if content.size else 0.0


def prepare_stage(history, eval_rows, tokens: dict[int, list[str]]) -> dict:
    vocab = build_vocab(history, tokens)
    fit_u, e1 = build_docs(history, history, vocab, tokens, "user_id", leave_one_out=True)
    fit_i, e2 = build_docs(history, history, vocab, tokens, "item_id", leave_one_out=True)
    eval_u, e3 = build_docs(history, eval_rows, vocab, tokens, "user_id", leave_one_out=False)
    eval_i, e4 = build_docs(history, eval_rows, vocab, tokens, "item_id", leave_one_out=False)
    return {
        "vocab": vocab,
        "fit_rows": history,
        "eval_rows": eval_rows,
        "fit_u": fit_u,
        "fit_i": fit_i,
        "eval_u": eval_u,
        "eval_i": eval_i,
        "stats": {
            "vocab_size": len(vocab),
            "empty_user_docs_fit": int(e1),
            "empty_item_docs_fit": int(e2),
            "empty_user_docs_eval": int(e3),
            "empty_item_docs_eval": int(e4),
            "unk_ratio_eval_user": round(unk_ratio(eval_u), 4),
            "unk_ratio_eval_item": round(unk_ratio(eval_i), 4),
            "mean_doc_len_eval_user": round(float((eval_u != PAD_ID).sum(1).mean()), 1),
            "mean_doc_len_eval_item": round(float((eval_i != PAD_ID).sum(1).mean()), 1),
        },
    }


def build_embedding_matrix(
    vocab: dict[str, int], ft_map: dict[str, np.ndarray], seed: int
) -> tuple[np.ndarray, float, float]:
    """Initialize embedding matrix: FastText for hits, N(0, ft_std) for OOV, 0 for PAD."""
    matched_vecs = [ft_map[w] for w in vocab if w in ft_map]
    ft_std = float(np.std(np.stack(matched_vecs))) if matched_vecs else 0.1
    rng = np.random.default_rng(seed)
    mat = np.zeros((len(vocab), EMBED_DIM), dtype=np.float32)
    covered = 0
    for w, idx in vocab.items():
        if idx == PAD_ID:
            continue
        if w in ft_map:
            mat[idx] = ft_map[w]
            covered += 1
        else:
            mat[idx] = rng.normal(loc=0.0, scale=ft_std, size=EMBED_DIM).astype(np.float32)
    coverage = covered / max(len(vocab) - 3, 1)
    return mat, coverage, ft_std


# ---------------------------------------------------------------------------
# Fixed DeepCoNN & Hybrid Model
# ---------------------------------------------------------------------------


class TextRatingModel(nn.Module):
    """Exact DeepCoNN (Zheng et al., 2017) + optional ID MF branch (Hybrid)."""

    def __init__(
        self,
        embedding_matrix: np.ndarray,
        global_mean: float,
        n_users: int,
        n_items: int,
        *,
        use_id: bool = False,
        id_k: int = 10,
        num_filters: int = 100,
        kernel_size: int = 3,
        latent_dim: int = 32,
        fm_k: int = 16,
        dropout: float = 0.3,
        latent_activation: str = "relu",
        freeze_embedding: bool = False,
    ) -> None:
        super().__init__()
        self.use_id = use_id
        self.latent_activation = latent_activation
        self.kernel_size = kernel_size

        self.embedding = nn.Embedding.from_pretrained(
            torch.as_tensor(embedding_matrix, dtype=torch.float32),
            freeze=freeze_embedding,
            padding_idx=PAD_ID,
        )
        embed_dim = embedding_matrix.shape[1]
        self.user_cnn = nn.Conv1d(embed_dim, num_filters, kernel_size, padding=kernel_size // 2)
        self.item_cnn = nn.Conv1d(embed_dim, num_filters, kernel_size, padding=kernel_size // 2)
        self.user_fc = nn.Linear(num_filters, latent_dim)
        self.item_fc = nn.Linear(num_filters, latent_dim)
        self.dropout = nn.Dropout(dropout)

        # bias=False removes duplicate bias with global_bias
        self.fm_linear = nn.Linear(2 * latent_dim, 1, bias=False)
        self.fm_V = nn.Parameter(torch.empty(2 * latent_dim, fm_k).uniform_(-0.05, 0.05))
        self.global_bias = nn.Parameter(torch.tensor([float(global_mean)], dtype=torch.float32))

        if use_id:
            self.user_bias = nn.Embedding(n_users, 1)
            self.item_bias = nn.Embedding(n_items, 1)
            self.P = nn.Embedding(n_users, id_k)
            self.Q = nn.Embedding(n_items, id_k)
            nn.init.zeros_(self.user_bias.weight)
            nn.init.zeros_(self.item_bias.weight)
            nn.init.normal_(self.P.weight, 0.0, 0.05)
            nn.init.normal_(self.Q.weight, 0.0, 0.05)

    def tower(self, doc: torch.Tensor, cnn: nn.Conv1d, fc: nn.Linear) -> torch.Tensor:
        # Dynamic trim trailing all-PAD columns: mathematically identical because
        # embedding(PAD)=0 and padded positions are masked to 0 after ReLU.
        non_pad = doc != PAD_ID
        max_len = int(non_pad.sum(dim=1).max().item())
        if max_len == 0:
            pooled = torch.zeros(doc.size(0), cnn.out_channels, device=doc.device, dtype=cnn.weight.dtype)
        else:
            trim_len = min(doc.size(1), max(max_len + self.kernel_size // 2, self.kernel_size))
            doc_t = doc[:, :trim_len]
            mask_t = non_pad[:, :trim_len]
            emb = self.embedding(doc_t).transpose(1, 2)  # (B, E, L')
            h = F.relu(cnn(emb))  # (B, F, L')
            h = h.masked_fill(~mask_t[:, None, :], 0.0)
            pooled = h.max(dim=2).values  # (B, F); exact 0 for empty docs
        latent = fc(self.dropout(pooled))
        return F.relu(latent) if self.latent_activation == "relu" else latent

    def encode(self, u_doc: torch.Tensor, i_doc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.tower(u_doc, self.user_cnn, self.user_fc),
            self.tower(i_doc, self.item_cnn, self.item_fc),
        )

    def forward(
        self,
        u_doc: torch.Tensor,
        i_doc: torch.Tensor,
        u_idx: torch.Tensor,
        i_idx: torch.Tensor,
        return_parts: bool = False,
    ):
        u_lat, i_lat = self.encode(u_doc, i_doc)
        z = torch.cat([u_lat, i_lat], dim=1)
        linear = self.fm_linear(z).squeeze(1)
        xv = z @ self.fm_V
        quadratic = 0.5 * (xv.pow(2) - (z.pow(2)) @ (self.fm_V.pow(2))).sum(dim=1)
        parts = {
            "global_bias": self.global_bias.expand_as(linear),
            "text_linear": linear,
            "text_quadratic": quadratic,
        }
        if self.use_id:
            parts["id_bias"] = (self.user_bias(u_idx) + self.item_bias(i_idx)).squeeze(1)
            parts["id_interaction"] = (self.P(u_idx) * self.Q(i_idx)).sum(dim=1)
        pred = sum(parts.values())
        return (pred, parts) if return_parts else pred

    def id_l2(self, u_idx: torch.Tensor, i_idx: torch.Tensor) -> torch.Tensor | float:
        if not self.use_id:
            return 0.0
        return (
            self.P(u_idx).pow(2).sum(dim=1)
            + self.Q(i_idx).pow(2).sum(dim=1)
            + self.user_bias(u_idx).pow(2).squeeze(1)
            + self.item_bias(i_idx).pow(2).squeeze(1)
        ).mean()


def make_loader(
    stage: dict,
    part: str,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int = 0,
    filter_empty_user: bool = False,
) -> DataLoader:
    rows = stage["fit_rows"] if part == "fit" else stage["eval_rows"]
    u_docs = stage[f"{part}_u"]
    i_docs = stage[f"{part}_i"]
    u_ids = np.array([r["user_id"] for r in rows], dtype=np.int64)
    i_ids = np.array([r["item_id"] for r in rows], dtype=np.int64)
    ratings = np.array([r["rating"] for r in rows], dtype=np.float32)
    if filter_empty_user:
        keep = (u_docs != PAD_ID).any(axis=1)
        u_docs, i_docs, u_ids, i_ids, ratings = (
            u_docs[keep],
            i_docs[keep],
            u_ids[keep],
            i_ids[keep],
            ratings[keep],
        )
    ds = TensorDataset(
        torch.as_tensor(u_docs, dtype=torch.long),
        torch.as_tensor(i_docs, dtype=torch.long),
        torch.as_tensor(u_ids, dtype=torch.long),
        torch.as_tensor(i_ids, dtype=torch.long),
        torch.as_tensor(ratings, dtype=torch.float32),
    )
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g)


@torch.no_grad()
def predict_model(model: TextRatingModel, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = [
        model(u.to(device), i.to(device), ui.to(device), ii.to(device)).cpu()
        for u, i, ui, ii, _ in loader
    ]
    return clip_rating(torch.cat(preds).numpy())


@torch.no_grad()
def dead_latent_rates(model: TextRatingModel, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    u_dead, u_total, i_dead, i_total = 0, 0, 0, 0
    for u, i, _, _, _ in loader:
        u_non_empty = (u != PAD_ID).any(dim=1)
        i_non_empty = (i != PAD_ID).any(dim=1)
        u_lat, i_lat = model.encode(u.to(device), i.to(device))
        if u_non_empty.any():
            u_dead += int((u_lat.cpu()[u_non_empty].abs().max(dim=1).values == 0).sum().item())
            u_total += int(u_non_empty.sum().item())
        if i_non_empty.any():
            i_dead += int((i_lat.cpu()[i_non_empty].abs().max(dim=1).values == 0).sum().item())
            i_total += int(i_non_empty.sum().item())
    return {
        "dead_user_rate": round(u_dead / max(u_total, 1), 4),
        "dead_item_rate": round(i_dead / max(i_total, 1), 4),
    }


@torch.no_grad()
def decompose_predictions(model: TextRatingModel, loader: DataLoader, device: torch.device) -> dict[str, dict[str, float]]:
    model.eval()
    buckets: dict[str, list[np.ndarray]] = collections.defaultdict(list)
    for u, i, ui, ii, _ in loader:
        _, parts = model(u.to(device), i.to(device), ui.to(device), ii.to(device), return_parts=True)
        for k, v in parts.items():
            buckets[k].append(v.cpu().numpy())
    arrs = {k: np.concatenate(v) for k, v in buckets.items()}
    arrs["text_total"] = arrs["text_linear"] + arrs["text_quadratic"]
    if "id_bias" in arrs:
        arrs["id_total"] = arrs["id_bias"] + arrs["id_interaction"]
    summary = {}
    for k, v in arrs.items():
        summary[k] = {
            "mean": round(float(np.mean(v)), 4),
            "std": round(float(np.std(v, ddof=1)), 4),
            "min": round(float(np.min(v)), 4),
            "max": round(float(np.max(v)), 4),
        }
    return summary


def build_optimizer(
    model: TextRatingModel,
    *,
    text_lr: float,
    text_wd: float = 1e-4,
    id_lr: float = 1e-2,
) -> torch.optim.Optimizer:
    id_param_names = {"user_bias.weight", "item_bias.weight", "P.weight", "Q.weight"}
    no_decay_names = {"global_bias"}
    text_decay, text_no_decay, id_params = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name in id_param_names:
            id_params.append(param)
        elif name in no_decay_names or name.endswith(".bias"):
            text_no_decay.append(param)
        else:
            text_decay.append(param)
    groups = [
        {"params": text_decay, "lr": text_lr, "weight_decay": text_wd},
        {"params": text_no_decay, "lr": text_lr, "weight_decay": 0.0},
    ]
    if id_params:
        # No global weight_decay on sparse ID embeddings; batch id_l2 regularizes active rows cleanly.
        groups.append({"params": id_params, "lr": id_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


def train_text_model(
    kind: str,
    stage: dict,
    ft_map: dict[str, np.ndarray],
    n_users: int,
    n_items: int,
    *,
    lr: float,
    seed: int,
    max_epochs: int,
    early_stop: bool,
    device: torch.device,
    patience: int = 4,
    batch_size: int = 64,
    dropout: float = 0.3,
    latent_activation: str = "relu",
    freeze_embedding: bool = False,
    filter_empty_user: bool = False,
    id_k: int = 10,
    id_lr: float = 1e-2,
    id_reg: float = 0.1,
    max_batches: int | None = None,
    log_prefix: str = "",
):
    set_seed(seed)
    emb, cov, ft_std = build_embedding_matrix(stage["vocab"], ft_map, seed)
    global_mean = float(np.mean([r["rating"] for r in stage["fit_rows"]]))
    model = TextRatingModel(
        emb,
        global_mean,
        n_users,
        n_items,
        use_id=(kind == "Hybrid"),
        id_k=id_k,
        dropout=dropout,
        latent_activation=latent_activation,
        freeze_embedding=freeze_embedding,
    ).to(device)
    opt = build_optimizer(model, text_lr=lr, text_wd=1e-4, id_lr=id_lr)
    fit_loader = make_loader(
        stage,
        "fit",
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        filter_empty_user=filter_empty_user,
    )
    eval_loader = make_loader(stage, "eval", batch_size=512, shuffle=False)
    y_eval = np.array([r["rating"] for r in stage["eval_rows"]], dtype=np.float64)

    history = []
    best = {"val_rmse": np.inf, "epoch": 0, "state": None}
    for ep in range(1, max_epochs + 1):
        model.train()
        t0, se, n = time.time(), 0.0, 0
        for b, (u, i, ui, ii, y) in enumerate(fit_loader):
            if max_batches is not None and b >= max_batches:
                break
            u, i, ui, ii, y = u.to(device), i.to(device), ui.to(device), ii.to(device), y.to(device)
            pred = model(u, i, ui, ii)
            mse = F.mse_loss(pred, y)
            loss = mse + id_reg * model.id_l2(ui, ii)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            se += float(mse.detach()) * len(y)
            n += len(y)
        rec = {
            "epoch": ep,
            "train_rmse": round(float(np.sqrt(se / max(n, 1))), 4),
            "seconds": round(time.time() - t0, 1),
        }
        if early_stop:
            val_r = rmse(y_eval, predict_model(model, eval_loader, device))
            rec["val_rmse"] = round(val_r, 5)
            if val_r < best["val_rmse"]:
                best = {
                    "val_rmse": val_r,
                    "epoch": ep,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
                }
        history.append(rec)
        print(f"{log_prefix} {rec}", flush=True)
        if early_stop and ep - best["epoch"] >= patience:
            break
    if early_stop and best["state"] is not None:
        model.load_state_dict(best["state"])
    dead = dead_latent_rates(model, eval_loader, device)
    return model, history, best["epoch"], float(best["val_rmse"]), dead, cov, ft_std


# ---------------------------------------------------------------------------
# Verification Assertions (run before every experiment)
# ---------------------------------------------------------------------------


def run_verification_assertions(stage: dict, ft_map: dict[str, np.ndarray], n_users: int, n_items: int) -> None:
    print("Running DeepCoNN / Hybrid implementation assertions...", flush=True)
    # 1. OOV embedding scale matches FastText std & PAD is strictly zero
    emb, cov, ft_std = build_embedding_matrix(stage["vocab"], ft_map, seed=42)
    assert np.all(emb[PAD_ID] == 0.0), "PAD embedding must be strictly zero"
    oov_indices = [idx for w, idx in stage["vocab"].items() if idx != PAD_ID and w not in ft_map]
    oov_std = float(np.std(emb[oov_indices]))
    assert abs(oov_std - ft_std) / ft_std < 0.05, f"OOV std {oov_std} != FastText std {ft_std}"

    # 2. PAD masking: empty doc pools to exact 0, and trailing PADs do not change output
    torch.manual_seed(0)
    model = TextRatingModel(emb, 4.39, n_users, n_items, use_id=True, id_k=10, freeze_embedding=False)
    model.eval()
    # Set positive Conv1d bias deliberately to catch unmasked PAD bug!
    with torch.no_grad():
        model.user_cnn.bias.fill_(2.5)
        model.item_cnn.bias.fill_(2.5)
        empty_doc = torch.zeros((2, MAX_DOC_LENGTH), dtype=torch.long)
        short_doc = torch.zeros((2, MAX_DOC_LENGTH), dtype=torch.long)
        short_doc[0, :5] = torch.tensor([3, 4, 5, 6, 7])
        short_doc[1, :5] = torch.tensor([3, 4, 5, 6, 7])
        # Check empty doc latent == F.relu(user_fc.bias) (pooled == 0)
        u_empty, _ = model.encode(empty_doc, empty_doc)
        expected_empty = F.relu(model.user_fc.bias).unsqueeze(0).expand_as(u_empty)
        assert torch.allclose(u_empty, expected_empty, atol=1e-6), "Empty doc did not pool to exact zero!"
        # Check dynamic trimming matches full-length masked conv
        u_short_a = model.tower(short_doc, model.user_cnn, model.user_fc)
        emb_full = model.embedding(short_doc).transpose(1, 2)
        h_full = F.relu(model.user_cnn(emb_full)).masked_fill(~(short_doc != PAD_ID)[:, None, :], 0.0)
        u_short_b = F.relu(model.user_fc(h_full.max(dim=2).values))
        assert torch.allclose(u_short_a, u_short_b, atol=1e-5), "Dynamic trim mismatch with full-length masked conv!"

        # 3. Exact FM formula vs explicit double sum
        u_idx = torch.tensor([0, 1])
        i_idx = torch.tensor([0, 1])
        pred, parts = model(short_doc, short_doc, u_idx, i_idx, return_parts=True)
        z = torch.cat(model.encode(short_doc, short_doc), dim=1)
        explicit_quad = torch.zeros(2)
        D = z.size(1)
        for a in range(D):
            for b in range(a + 1, D):
                explicit_quad += (model.fm_V[a] @ model.fm_V[b]) * z[:, a] * z[:, b]
        assert torch.allclose(parts["text_quadratic"], explicit_quad, atol=1e-5), "FM quadratic mismatch!"
        assert torch.allclose(pred, sum(parts.values()), atol=1e-6), "Additive decomposition mismatch!"
        assert model.fm_linear.bias is None, "fm_linear must have bias=False"

    # 4. PAD embedding stays strictly 0 after AdamW step with weight decay
    model.train()
    opt = build_optimizer(model, text_lr=1e-3, text_wd=1e-4, id_lr=1e-2)
    y = torch.tensor([4.0, 5.0])
    loss = F.mse_loss(model(short_doc, short_doc, u_idx, i_idx), y) + 0.1 * model.id_l2(u_idx, i_idx)
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert float(model.embedding.weight[PAD_ID].abs().max().item()) == 0.0, "PAD row drifted after step!"
    assert float(model.user_bias.weight[0].abs().item()) > 1e-4, "Hybrid ID bias failed to update!"
    assert float(model.user_bias.weight[2].abs().item()) == 0.0, "Unseen user ID bias should stay 0!"

    print(
        f"All assertions PASSED! (FastText cov={cov:.1%}, ft_std={ft_std:.4f}, oov_std={oov_std:.4f})",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test only (writes to /tmp)")
    parser.add_argument("--no-resume", action="store_true", help="Ignore cached validation checkpoint")
    args = parser.parse_args()

    smoke = args.smoke
    use_resume = (not smoke) and (not args.no_resume)
    ckpt_path = CACHE_DIR / "v1_revision_checkpoint.json"
    ckpt = {"dc_runs": [], "dc_best": None, "hyb_runs": []}
    if use_resume and ckpt_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        print(
            f"Loaded checkpoint ({ckpt_path.name}): "
            f"dc_runs={len(ckpt.get('dc_runs', []))}, hyb_runs={len(ckpt.get('hyb_runs', []))}",
            flush=True,
        )
    results_dir = Path("/tmp/v1_revision_smoke") if smoke else (HERE / "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    seeds = [42] if smoke else SEEDS

    torch.set_num_threads(min(os.cpu_count() or 8, 10))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(SPLIT_SEED)
    print(f"device={device}, threads={torch.get_num_threads()}, smoke={smoke}, results={results_dir}", flush=True)

    # 1. Data & exact split
    data, train, inner, val, test_eval, n_users, n_items, data_stats, split_stats = load_and_split_data()
    print(f"Data: {data_stats}", flush=True)
    print(f"Split: {split_stats}", flush=True)

    y_val = np.array([r["rating"] for r in val], dtype=np.float64)
    y_test = np.array([r["rating"] for r in test_eval], dtype=np.float64)
    report: dict = {}

    # 2. Baselines
    mu_inner = float(np.mean([r["rating"] for r in inner]))
    mu_train = float(np.mean([r["rating"] for r in train]))
    report["Global mean"] = {
        "val_rmse": rmse(y_val, np.full(len(y_val), mu_inner)),
        "params": {},
        "test_preds": {s: np.full(len(y_test), mu_train) for s in seeds},
    }
    assert abs(report["Global mean"]["val_rmse"] - 0.72459) < 1e-4, "Val split mismatch!"

    bias_grid = {
        (ru, ri): rmse(y_val, fit_bias(inner, n_users, n_items, ru, ri)(val))
        for ru in [1, 3, 5, 10, 20]
        for ri in [1, 3, 5, 10, 25, 50]
    }
    best_bias = min(bias_grid, key=bias_grid.get)
    bias_pred = fit_bias(train, n_users, n_items, *best_bias)(test_eval)
    report["User+item bias"] = {
        "val_rmse": bias_grid[best_bias],
        "params": {"reg_user": best_bias[0], "reg_item": best_bias[1]},
        "test_preds": {s: bias_pred for s in seeds},
    }
    print(
        f"Baselines | Global mean val={report['Global mean']['val_rmse']:.4f} "
        f"| User+item bias val={report['User+item bias']['val_rmse']:.4f} {best_bias}",
        flush=True,
    )

    # 3. Matrix Factorization
    mf_max_epochs = 5 if smoke else 100
    mf_grid = (
        [(10, 0.01, 0.1)]
        if smoke
        else [(k, lr, reg) for k in [10, 32] for lr in [0.002, 0.005, 0.01] for reg in [0.02, 0.1]]
    )
    t0 = time.time()
    mf_curves, mf_best = {}, None
    for k, lr, reg in mf_grid:
        m = MF(inner, n_users, n_items, k, lr, reg, seed=SPLIT_SEED)
        curve = []
        for _ in range(1, mf_max_epochs + 1):
            m.run_epoch()
            curve.append(rmse(y_val, m.predict(val)))
        ep_best = int(np.argmin(curve)) + 1
        val_min = float(min(curve))
        mf_curves[f"k{k}_lr{lr}_reg{reg}"] = [round(v, 4) for v in curve]
        print(
            f"[MF] k={k:2d} lr={lr:<6} reg={reg:<4} best_ep={ep_best:3d} val={val_min:.4f}",
            flush=True,
        )
        if mf_best is None or val_min < mf_best["val_rmse"]:
            mf_best = {"k": k, "lr": lr, "reg": reg, "epochs": ep_best, "val_rmse": val_min}
    print(f">>> MF selected: {mf_best} ({time.time() - t0:.1f}s)", flush=True)

    mf_test_preds = {}
    for s in seeds:
        m = MF(train, n_users, n_items, mf_best["k"], mf_best["lr"], mf_best["reg"], seed=s)
        for _ in range(mf_best["epochs"]):
            m.run_epoch()
        mf_test_preds[s] = m.predict(test_eval)
        print(f"[MF final seed={s}] test RMSE={rmse(y_test, mf_test_preds[s]):.4f}", flush=True)
    report["MF"] = {
        "val_rmse": mf_best["val_rmse"],
        "params": {k: mf_best[k] for k in ["k", "lr", "reg", "epochs"]},
        "test_preds": mf_test_preds,
    }

    # 4. Text Tokenization, FastText, Documents, Assertions
    tokens = tokenize_corpus(data)
    ft_map = load_fasttext_subset(tokens)
    t0 = time.time()
    stage_select = prepare_stage(inner, val, tokens)
    stage_final = prepare_stage(train, test_eval, tokens)
    for st in (stage_select, stage_final):
        _, cov, ft_std = build_embedding_matrix(st["vocab"], ft_map, seed=0)
        st["stats"]["fasttext_coverage"] = round(cov, 4)
        st["stats"]["fasttext_std"] = round(ft_std, 5)
    print(f"Docs built in {time.time() - t0:.1f}s", flush=True)
    print(f"  select stats: {stage_select['stats']}", flush=True)
    print(f"  final  stats: {stage_final['stats']}", flush=True)

    run_verification_assertions(stage_select, ft_map, n_users, n_items)

    # 5. DeepCoNN Validation Selection
    dc_max_epochs = 2 if smoke else 20
    dc_patience = 3
    max_batches = 25 if smoke else None

    if smoke:
        dc_grid = [
            {"freeze_embedding": True, "latent_activation": "relu", "lr": 1e-3, "filter_empty_user": False},
            {"freeze_embedding": False, "latent_activation": "linear", "lr": 3e-4, "filter_empty_user": False},
        ]
    else:
        dc_grid = [
            {"freeze_embedding": fe, "latent_activation": act, "lr": lr, "filter_empty_user": False}
            for fe in [True, False]
            for act in ["relu", "linear"]
            for lr in [1e-3, 3e-4]
        ]

    if use_resume and len(ckpt.get("dc_runs", [])) >= 9 and ckpt.get("dc_best") is not None:
        dc_runs = ckpt["dc_runs"]
        dc_best = ckpt["dc_best"]
        print(
            f">>> Resumed DeepCoNN selection ({len(dc_runs)} runs): "
            f"{ {k: dc_best[k] for k in dc_best if k != 'history'} }",
            flush=True,
        )
    else:
        dc_runs = []
        for cfg in dc_grid:
            tag = (
                f"[DeepCoNN freeze={cfg['freeze_embedding']} act={cfg['latent_activation']} "
                f"lr={cfg['lr']} filt={cfg['filter_empty_user']}]"
            )
            _, hist, ep, v, dead, _, _ = train_text_model(
                "DeepCoNN",
                stage_select,
                ft_map,
                n_users,
                n_items,
                lr=cfg["lr"],
                seed=SPLIT_SEED,
                max_epochs=dc_max_epochs,
                early_stop=True,
                device=device,
                patience=dc_patience,
                latent_activation=cfg["latent_activation"],
                freeze_embedding=cfg["freeze_embedding"],
                filter_empty_user=cfg["filter_empty_user"],
                max_batches=max_batches,
                log_prefix=tag,
            )
            dc_runs.append({**cfg, "epochs": ep, "val_rmse": round(v, 5), "dead_latent": dead, "history": hist})

        # Controlled ablation: test filtering 1-review empty-LOO users on the winning core text config
        if not smoke:
            core_best = min(dc_runs, key=lambda r: r["val_rmse"])
            ablation_cfg = {
                "freeze_embedding": core_best["freeze_embedding"],
                "latent_activation": core_best["latent_activation"],
                "lr": core_best["lr"],
                "filter_empty_user": True,
            }
            tag = (
                f"[DeepCoNN freeze={ablation_cfg['freeze_embedding']} act={ablation_cfg['latent_activation']} "
                f"lr={ablation_cfg['lr']} filt=True]"
            )
            _, hist, ep, v, dead, _, _ = train_text_model(
                "DeepCoNN",
                stage_select,
                ft_map,
                n_users,
                n_items,
                lr=ablation_cfg["lr"],
                seed=SPLIT_SEED,
                max_epochs=dc_max_epochs,
                early_stop=True,
                device=device,
                patience=dc_patience,
                latent_activation=ablation_cfg["latent_activation"],
                freeze_embedding=ablation_cfg["freeze_embedding"],
                filter_empty_user=True,
                max_batches=max_batches,
                log_prefix=tag,
            )
            dc_runs.append({**ablation_cfg, "epochs": ep, "val_rmse": round(v, 5), "dead_latent": dead, "history": hist})

        dc_best = min(dc_runs, key=lambda r: r["val_rmse"])
        print(f">>> DeepCoNN selected: { {k: dc_best[k] for k in dc_best if k != 'history'} }", flush=True)
        if not smoke:
            ckpt["dc_runs"] = dc_runs
            ckpt["dc_best"] = dc_best
            ckpt_path.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8")

    # 6. Hybrid Validation Selection (using DeepCoNN's best text config + tuning ID branch)
    if smoke:
        hyb_grid = [{"id_lr": 1e-2, "id_reg": 0.1}]
    else:
        hyb_grid = [{"id_lr": ilr, "id_reg": ireg} for ilr in [5e-3, 1e-2, 2e-2] for ireg in [0.1, 0.2]]

    hyb_runs = list(ckpt.get("hyb_runs", [])) if use_resume else []
    done_hyb = {(r["id_lr"], r["id_reg"]) for r in hyb_runs}
    for hcfg in hyb_grid:
        if (hcfg["id_lr"], hcfg["id_reg"]) in done_hyb:
            print(f"[Hybrid id_lr={hcfg['id_lr']} id_reg={hcfg['id_reg']}] resumed from checkpoint", flush=True)
            continue
        tag = f"[Hybrid id_lr={hcfg['id_lr']} id_reg={hcfg['id_reg']}]"
        _, hist, ep, v, dead, _, _ = train_text_model(
            "Hybrid",
            stage_select,
            ft_map,
            n_users,
            n_items,
            lr=dc_best["lr"],
            seed=SPLIT_SEED,
            max_epochs=dc_max_epochs,
            early_stop=True,
            device=device,
            patience=dc_patience,
            latent_activation=dc_best["latent_activation"],
            freeze_embedding=dc_best["freeze_embedding"],
            filter_empty_user=False,  # Keep all users so ID branch sees full train like MF
            id_k=mf_best["k"],
            id_lr=hcfg["id_lr"],
            id_reg=hcfg["id_reg"],
            max_batches=max_batches,
            log_prefix=tag,
        )
        hyb_runs.append(
            {
                "lr": dc_best["lr"],
                "freeze_embedding": dc_best["freeze_embedding"],
                "latent_activation": dc_best["latent_activation"],
                "id_k": mf_best["k"],
                **hcfg,
                "epochs": ep,
                "val_rmse": round(v, 5),
                "dead_latent": dead,
                "history": hist,
            }
        )
        if not smoke:
            ckpt["hyb_runs"] = hyb_runs
            ckpt_path.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8")
    hyb_best = min(hyb_runs, key=lambda r: r["val_rmse"])
    print(f">>> Hybrid selected: { {k: hyb_best[k] for k in hyb_best if k != 'history'} }", flush=True)

    # 7. Final Training (full train, 3 seeds) -> 1-shot Test Evaluation
    text_selection = {
        "DeepCoNN": {"best": {k: dc_best[k] for k in dc_best if k != "history"}, "runs": dc_runs},
        "Hybrid": {"best": {k: hyb_best[k] for k in hyb_best if k != "history"}, "runs": hyb_runs},
    }
    decompositions = {}
    final_dead = {}
    final_eval_loader = make_loader(stage_final, "eval", batch_size=512, shuffle=False)

    for kind, sel in [("DeepCoNN", dc_best), ("Hybrid", hyb_best)]:
        preds = {}
        dead_list = []
        for s in seeds:
            model, hist, _, _, dead, _, _ = train_text_model(
                kind,
                stage_final,
                ft_map,
                n_users,
                n_items,
                lr=sel["lr"],
                seed=s,
                max_epochs=sel["epochs"],
                early_stop=False,
                device=device,
                latent_activation=sel["latent_activation"],
                freeze_embedding=sel["freeze_embedding"],
                filter_empty_user=sel.get("filter_empty_user", False),
                id_k=mf_best["k"],
                id_lr=sel.get("id_lr", 1e-2),
                id_reg=sel.get("id_reg", 0.1),
                max_batches=max_batches,
                log_prefix=f"[{kind} final seed={s}]",
            )
            preds[s] = predict_model(model, final_eval_loader, device)
            dead_list.append(dead)
            if s == seeds[0]:
                decompositions[kind] = decompose_predictions(model, final_eval_loader, device)
            print(f"{kind} seed {s}: test RMSE={rmse(y_test, preds[s]):.4f}, dead={dead}", flush=True)
        final_dead[kind] = dead_list
        params_out = {
            "lr": sel["lr"],
            "epochs": sel["epochs"],
            "freeze_embedding": sel["freeze_embedding"],
            "latent_activation": sel["latent_activation"],
            "filter_empty_user": sel.get("filter_empty_user", False),
        }
        if kind == "Hybrid":
            params_out.update({"id_k": mf_best["k"], "id_lr": sel["id_lr"], "id_reg": sel["id_reg"]})
        report[kind] = {"val_rmse": sel["val_rmse"], "params": params_out, "test_preds": preds}

    # 8. Comparison Table & User History Buckets
    model_order = ["Global mean", "User+item bias", "MF", "DeepCoNN", "Hybrid"]
    mf_mat = np.stack([report["MF"]["test_preds"][s] for s in seeds])
    comparison = []
    for name in model_order:
        mat = np.stack([report[name]["test_preds"][s] for s in seeds])
        r_vals = [rmse(y_test, p) for p in mat]
        a_vals = [mae(y_test, p) for p in mat]
        row = {
            "model": name,
            "val_rmse": round(float(report[name]["val_rmse"]), 5),
            "test_rmse_mean": round(float(np.mean(r_vals)), 5),
            "test_rmse_sd": round(float(np.std(r_vals, ddof=1)) if len(r_vals) > 1 else 0.0, 5),
            "test_mae_mean": round(float(np.mean(a_vals)), 5),
            "test_mae_sd": round(float(np.std(a_vals, ddof=1)) if len(a_vals) > 1 else 0.0, 5),
            "diff_vs_mf": None,
            "diff_ci_low": None,
            "diff_ci_high": None,
        }
        if name != "MF":
            d, lo, hi = paired_bootstrap_diff(y_test, mat, mf_mat)
            row["diff_vs_mf"] = round(d, 5)
            row["diff_ci_low"] = round(lo, 5)
            row["diff_ci_high"] = round(hi, 5)
        comparison.append(row)

    train_u_cnt = collections.Counter(r["user_id"] for r in train)
    hist_cnt = np.array([train_u_cnt[r["user_id"]] for r in test_eval])
    buckets = {
        "1-2": (hist_cnt >= 1) & (hist_cnt <= 2),
        "3-9": (hist_cnt >= 3) & (hist_cnt <= 9),
        "10+": hist_cnt >= 10,
    }
    rmse_by_hist: dict[str, dict[str, float]] = {}
    for bname, mask in buckets.items():
        rmse_by_hist[bname] = {}
        for name in model_order:
            p_mean = np.mean([report[name]["test_preds"][s] for s in seeds], axis=0)
            rmse_by_hist[bname][name] = round(rmse(y_test[mask], p_mean[mask]), 5)
        rmse_by_hist[bname]["n_rows"] = float(mask.sum())

    # 9. Save Artifacts
    # predictions_test.csv
    pred_cols = ["row_index", "user_id", "item_id", "user_name", "item_name", "rating"]
    for name in model_order:
        if name in ("Global mean", "User+item bias"):
            pred_cols.append(name)
        else:
            for s in seeds:
                pred_cols.append(f"{name}_seed{s}")
    with open(results_dir / "predictions_test.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(pred_cols)
        for idx_row, r in enumerate(test_eval):
            vals = [r["orig_idx"], r["user_id"], r["item_id"], r["user_name"], r["item_name"], r["rating"]]
            for name in model_order:
                if name in ("Global mean", "User+item bias"):
                    vals.append(round(float(report[name]["test_preds"][seeds[0]][idx_row]), 5))
                else:
                    for s in seeds:
                        vals.append(round(float(report[name]["test_preds"][s][idx_row]), 5))
            w.writerow(vals)

    metrics = {
        "data": data_stats,
        "split": split_stats,
        "text_stages": {"select": stage_select["stats"], "final": stage_final["stats"]},
        "comparison": comparison,
        "rmse_by_user_history": rmse_by_hist,
        "decompositions": decompositions,
        "dead_latent_final": final_dead,
        "selection": {
            "User+item bias": report["User+item bias"]["params"],
            "MF": mf_best,
            "MF_curves_val_rmse": mf_curves,
            **text_selection,
        },
    }
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )

    run_config = {
        "script": "run_v1_revision.py",
        "notebook": "diningcode_revision.ipynb",
        "smoke": smoke,
        "source_files": {rel: sha256_file(HERE / rel) for rel, _ in SOURCE_FILES},
        "tokenizer": "kiwipiepy (lemmatized VV/VA/VX/VCP/VCN + 다)",
        "fasttext": {"path": FASTTEXT_PATH.name, "scan": "full_2M", "oov_init": "N(0, ft_std)"},
        "split_seed": SPLIT_SEED,
        "model_seeds": seeds,
        "text": {
            "max_vocab_size": MAX_VOCAB_SIZE,
            "max_doc_length": MAX_DOC_LENGTH,
            "max_review_length": MAX_REVIEW_LENGTH,
            "doc_order": "newest_first_with_SEP",
            "pad_masking": True,
            "fm_linear_bias": False,
            "fm_v_init": "U[-0.05, 0.05]",
            "batch_size": 64,
            "max_epochs": dc_max_epochs,
            "patience": dc_patience,
            "optimizer": "AdamW(text_wd=1e-4, id_wd=0 + batch id_l2)",
            "grad_clip": 1.0,
            "dropout": 0.3,
            "num_filters": 100,
            "kernel_size": 3,
            "latent_dim": 32,
            "fm_k": 16,
        },
        "mf": {"grid": mf_grid, "max_epochs": mf_max_epochs, "init": "N(0, 0.1)"},
        "selected": {name: report[name]["params"] for name in model_order},
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(device),
            "threads": torch.get_num_threads(),
        },
    }
    (results_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    # Generate results/summary.md
    def fmt_row(row: dict) -> str:
        name = row["model"]
        diff = (
            "–"
            if name == "MF"
            else f"{row['diff_vs_mf']:+.4f} [{row['diff_ci_low']:+.4f}, {row['diff_ci_high']:+.4f}]"
        )
        sd_r = f" ± {row['test_rmse_sd']:.4f}" if name in ("MF", "DeepCoNN", "Hybrid") else ""
        sd_a = f" ± {row['test_mae_sd']:.4f}" if name in ("MF", "DeepCoNN", "Hybrid") else ""
        return (
            f"| {name} | {row['val_rmse']:.4f} | {row['test_rmse_mean']:.4f}{sd_r} | "
            f"{row['test_mae_mean']:.4f}{sd_a} | {diff} |"
        )

    p = {n: report[n]["params"] for n in model_order}
    dc_p = p["DeepCoNN"]
    hyb_p = p["Hybrid"]
    lines = [
        "# v1 재실험 결과: MF · DeepCoNN · Hybrid",
        "",
        "[`run_v1_revision.py`](../run_v1_revision.py) 및 [`diningcode_revision.ipynb`](../diningcode_revision.ipynb) 실행 시 자동 생성된다. 이전 수치와의 관계는 아래에 기록했다.",
        "",
        "## 조건",
        "",
        f"- 데이터: 서울 · 경기 크롤링 {data_stats['raw_rows']:,}행 → 중복 제거 {data_stats['final_rows']:,}행 "
        f"(사용자 {data_stats['users']:,}명, 식당 {data_stats['items']}곳, sparsity {data_stats['sparsity']:.2%})",
        f"- Split: 사용자별 80/20 (seed {SPLIT_SEED}). Train {split_stats['train']:,} = inner {split_stats['inner_train']:,} "
        f"+ validation {split_stats['validation']:,}. Test {split_stats['test_evaluated']:,}행 / {split_stats['test_users']:,}명 "
        "(리뷰 3건 이상 사용자, train에 있는 식당)",
        "- 선택은 validation으로만, test는 train 전체로 재학습한 뒤 1회 평가. 모든 예측은 [1, 5] clip",
        f"- 모델 seed {seeds}: 평균 ± 표준편차. 차이는 MF 대비 RMSE, paired bootstrap 95% 구간 (음수 = MF보다 낮음)",
        "- 텍스트 문서: `kiwipiepy` 형태소(용언 원형화) + 한국어 FastText 전체 200만 어휘 초기화(OOV는 FastText 실측 std 맞춤), 최신순 리뷰당 최대 80토큰 + `<SEP>` 구분자(최대 550토큰), `<PAD>` 마스킹, 학습 행은 자기 리뷰 제외(leave-one-out). 맛 · 가격 · 응대 미사용",
        "",
        "## 비교",
        "",
        "| 모델 | Validation RMSE | Test RMSE | Test MAE | vs MF ΔRMSE [95% CI] |",
        "|---|---:|---:|---:|---:|",
        *[fmt_row(row) for row in comparison],
        "",
        "선택된 설정",
        "",
        f"- User+item bias: reg_user {p['User+item bias']['reg_user']}, reg_item {p['User+item bias']['reg_item']}",
        f"- MF: k {p['MF']['k']}, lr {p['MF']['lr']}, reg {p['MF']['reg']}, {p['MF']['epochs']} epochs",
        f"- DeepCoNN: lr {dc_p['lr']}, {dc_p['epochs']} epochs, freeze_embedding={dc_p['freeze_embedding']}, "
        f"latent_activation={dc_p['latent_activation']}, filter_empty_user={dc_p['filter_empty_user']}",
        f"- Hybrid: text lr {hyb_p['lr']}, {hyb_p['epochs']} epochs, freeze_embedding={hyb_p['freeze_embedding']}, "
        f"latent_activation={hyb_p['latent_activation']}, ID k {hyb_p['id_k']}, ID lr {hyb_p['id_lr']}, ID reg {hyb_p['id_reg']}",
        "",
        "## 사용자 train 이력 수별 Test RMSE (seed 평균 예측)",
        "",
        "| 모델 | 1-2 | 3-9 | 10+ |",
        "|---|---:|---:|---:|",
        *[
            f"| {n} | {rmse_by_hist['1-2'][n]:.4f} | {rmse_by_hist['3-9'][n]:.4f} | {rmse_by_hist['10+'][n]:.4f} |"
            for n in model_order
        ],
        f"| 행 수 | {int(rmse_by_hist['1-2']['n_rows'])} | {int(rmse_by_hist['3-9']['n_rows'])} | {int(rmse_by_hist['10+']['n_rows'])} |",
        "",
        "## 내부 구성 분해 (seed 42 test 예측)",
        "",
        f"- DeepCoNN: `text_total` std={decompositions['DeepCoNN']['text_total']['std']:.4f}, "
        f"dead_latent={final_dead['DeepCoNN'][0]}",
        f"- Hybrid: `text_total` std={decompositions['Hybrid']['text_total']['std']:.4f}, "
        f"`id_total` std={decompositions['Hybrid']['id_total']['std']:.4f} "
        f"(`id_bias` std={decompositions['Hybrid']['id_bias']['std']:.4f}, "
        f"`id_interaction` std={decompositions['Hybrid']['id_interaction']['std']:.4f}), "
        f"dead_latent={final_dead['Hybrid'][0]}",
        "",
        "## 이전 기록과의 관계",
        "",
        "기존 README 수치(MF 0.7098, DeepCoNN v1 0.8045, Improved 0.5749)는 split · 입력 문서 · 선택 규칙이 달라 위 표와 비교하지 않는다. "
        "DeepCoNN v1(`diningcode_analysis.ipynb`)은 test 리뷰로 test 문서를 만들었고, Improved는 정답 리뷰가 입력 문서와 side feature에 들어 있었으며 test 기준으로 checkpoint를 골랐다. "
        "이전 수정본(Okt + FastText 300k, OOV std=0.6, PAD 미마스킹, 단일 lr Hybrid)에서는 DeepCoNN 0.6949 ± 0.0021, Hybrid 0.6946 ± 0.0016이었고, "
        "위 표는 해당 구현 결함(OOV 스케일, PAD 마스킹, 문서 구성, Hybrid ID 별도 최적화)을 수정한 재실험 결과다. "
        "원본 MF 설정 점검 결과는 `v1_mf_audit_metrics.json`에 있다 (고정 설정 test RMSE 0.7088, validation 튜닝 시 0.6848, user+item bias 0.6745).",
        "",
        "## 파일",
        "",
        "| 파일 | 내용 |",
        "|---|---|",
        "| `summary.md` | 이 문서 |",
        "| `metrics.json` | 데이터 · split 통계, 비교표, 이력 구간별 RMSE, 내부 분해, 선택 과정 |",
        "| `predictions_test.csv` | Test 행별 실제 평점과 모델 · seed별 예측 |",
        "| `run_config.json` | 입력 파일 SHA-256, seed, 하이퍼파라미터, 실행 환경 |",
        "| `v1_mf_audit_metrics.json` | 원본 MF 측정 점검 결과 (matfac 동작, 튜닝 부족, baseline) |",
    ]
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== FINAL SUMMARY ===", flush=True)
    for row in comparison:
        print(fmt_row(row), flush=True)
    print(f"Hybrid decomposition (seed {seeds[0]}): {decompositions['Hybrid']}", flush=True)


if __name__ == "__main__":
    main()
