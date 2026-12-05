"""Focused DeepCoNN-only LR + CosineAnnealingLR + epoch tuning experiment.

Reuses the exact data, split (inner=9,449, val=2,392, test=2,093), Kiwi+FastText
cache, and fixed DeepCoNN architecture from run_v1_revision.py. Tests whether
lower learning rates and per-step cosine decay eliminate the end-of-epoch mean
bias drift (+0.08..+0.11) observed under constant lr=3e-4.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import run_v1_revision as rev

HERE = Path(__file__).resolve().parent
CKPT_PATH = rev.CACHE_DIR / "deepconn_lr_tuning_ckpt.json"
OUT_PATH = rev.CACHE_DIR / "deepconn_lr_tuning_results.json"


def train_deepconn_cosine(
    stage: dict,
    ft_map: dict[str, np.ndarray],
    n_users: int,
    n_items: int,
    *,
    lr: float,
    epochs: int,
    seed: int,
    device: torch.device,
    eta_min: float = 1e-6,
    batch_size: int = 64,
    dropout: float = 0.3,
    latent_activation: str = "linear",
    freeze_embedding: bool = False,
    eval_every_epoch: bool = True,
    log_prefix: str = "",
):
    rev.set_seed(seed)
    emb, cov, ft_std = rev.build_embedding_matrix(stage["vocab"], ft_map, seed)
    global_mean = float(np.mean([r["rating"] for r in stage["fit_rows"]]))
    model = rev.TextRatingModel(
        emb,
        global_mean,
        n_users,
        n_items,
        use_id=False,
        dropout=dropout,
        latent_activation=latent_activation,
        freeze_embedding=freeze_embedding,
    ).to(device)
    opt = rev.build_optimizer(model, text_lr=lr, text_wd=1e-4)
    fit_loader = rev.make_loader(stage, "fit", batch_size=batch_size, shuffle=True, seed=seed)
    eval_loader = rev.make_loader(stage, "eval", batch_size=512, shuffle=False)
    y_eval = np.array([r["rating"] for r in stage["eval_rows"]], dtype=np.float64)

    total_steps = epochs * len(fit_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=eta_min)

    history = []
    for ep in range(1, epochs + 1):
        model.train()
        t0, se, n = time.time(), 0.0, 0
        for u, i, ui, ii, y in fit_loader:
            u, i, ui, ii, y = u.to(device), i.to(device), ui.to(device), ii.to(device), y.to(device)
            pred = model(u, i, ui, ii)
            loss = F.mse_loss(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
            se += float(loss.detach()) * len(y)
            n += len(y)
        rec = {
            "epoch": ep,
            "lr_end": round(float(scheduler.get_last_lr()[0]), 7),
            "train_rmse": round(float(np.sqrt(se / max(n, 1))), 4),
            "seconds": round(time.time() - t0, 1),
        }
        if eval_every_epoch or ep == epochs:
            preds = rev.predict_model(model, eval_loader, device)
            rec["val_rmse"] = round(rev.rmse(y_eval, preds), 5)
            rec["val_bias"] = round(float(preds.mean() - y_eval.mean()), 5)
        history.append(rec)
        print(f"{log_prefix} {rec}", flush=True)

    dead = rev.dead_latent_rates(model, eval_loader, device)
    final_val = history[-1].get("val_rmse")
    return model, history, final_val, dead


def main():
    torch.set_num_threads(min(os.cpu_count() or 8, 10))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rev.set_seed(rev.SPLIT_SEED)

    data, train, inner, val, test_eval, n_users, n_items, _, _ = rev.load_and_split_data()
    tokens = rev.tokenize_corpus(data)
    ft_map = rev.load_fasttext_subset(tokens)
    stage_select = rev.prepare_stage(inner, val, tokens)
    stage_final = rev.prepare_stage(train, test_eval, tokens)
    y_test = np.array([r["rating"] for r in test_eval], dtype=np.float64)

    # Load saved MF predictions from results/predictions_test.csv for exact paired bootstrap comparison
    with open(HERE / "results/predictions_test.csv", encoding="utf-8-sig") as fh:
        saved_rows = list(csv.DictReader(fh))
    assert len(saved_rows) == len(test_eval)
    mf_mat = np.stack([[float(r[f"MF_seed{s}"]) for r in saved_rows] for s in rev.SEEDS])
    prev_dc_mat = np.stack([[float(r[f"DeepCoNN_seed{s}"]) for r in saved_rows] for s in rev.SEEDS])

    grid = [
        {"lr": 3e-4, "epochs": 4, "schedule": "cosine", "eta_min": 1e-6},
        {"lr": 3e-4, "epochs": 6, "schedule": "cosine", "eta_min": 1e-6},
        {"lr": 1e-4, "epochs": 6, "schedule": "cosine", "eta_min": 1e-6},
        {"lr": 1e-4, "epochs": 10, "schedule": "cosine", "eta_min": 1e-6},
        {"lr": 5e-5, "epochs": 10, "schedule": "cosine", "eta_min": 1e-6},
    ]

    ckpt = {"runs": []}
    if CKPT_PATH.exists():
        ckpt = json.loads(CKPT_PATH.read_text(encoding="utf-8"))
        print(f"Resumed {len(ckpt['runs'])} DeepCoNN tuning runs from checkpoint", flush=True)

    done_keys = {(r["lr"], r["epochs"]) for r in ckpt["runs"]}
    for cfg in grid:
        if (cfg["lr"], cfg["epochs"]) in done_keys:
            print(f"[DeepCoNN lr={cfg['lr']} ep={cfg['epochs']}] already in checkpoint", flush=True)
            continue
        tag = f"[DeepCoNN-cos lr={cfg['lr']} T={cfg['epochs']}]"
        _, hist, final_val, dead = train_deepconn_cosine(
            stage_select,
            ft_map,
            n_users,
            n_items,
            lr=cfg["lr"],
            epochs=cfg["epochs"],
            seed=rev.SPLIT_SEED,
            device=device,
            eta_min=cfg["eta_min"],
            eval_every_epoch=True,
            log_prefix=tag,
        )
        ckpt["runs"].append({**cfg, "val_rmse": final_val, "val_bias": hist[-1]["val_bias"], "dead_latent": dead, "history": hist})
        CKPT_PATH.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8")

    best = min(ckpt["runs"], key=lambda r: r["val_rmse"])
    print(f">>> Best DeepCoNN-cosine on val: lr={best['lr']} epochs={best['epochs']} val_rmse={best['val_rmse']:.5f} val_bias={best['val_bias']:+.5f}", flush=True)

    # Final 3-seed evaluation on full train -> test_eval
    final_eval_loader = rev.make_loader(stage_final, "eval", batch_size=512, shuffle=False)
    seed_preds = {}
    seed_stats = []
    decomp_seed42 = None
    for s in rev.SEEDS:
        model, hist, _, dead = train_deepconn_cosine(
            stage_final,
            ft_map,
            n_users,
            n_items,
            lr=best["lr"],
            epochs=best["epochs"],
            seed=s,
            device=device,
            eta_min=best["eta_min"],
            eval_every_epoch=False,
            log_prefix=f"[DeepCoNN-cos final seed={s}]",
        )
        preds = rev.predict_model(model, final_eval_loader, device)
        seed_preds[s] = preds
        r_val = rev.rmse(y_test, preds)
        m_val = rev.mae(y_test, preds)
        b_val = float(preds.mean() - y_test.mean())
        seed_stats.append(
            {
                "seed": s,
                "test_rmse": round(r_val, 5),
                "test_mae": round(m_val, 5),
                "pred_bias": round(b_val, 5),
                "dead_latent": dead,
            }
        )
        if s == rev.SEEDS[0]:
            decomp_seed42 = rev.decompose_predictions(model, final_eval_loader, device)
        print(
            f"DeepCoNN-cos seed {s}: test RMSE={r_val:.5f}, MAE={m_val:.5f}, bias={b_val:+.5f}, dead={dead}",
            flush=True,
        )

    dc_mat = np.stack([seed_preds[s] for s in rev.SEEDS])
    rmses = [rev.rmse(y_test, p) for p in dc_mat]
    maes = [rev.mae(y_test, p) for p in dc_mat]
    d_mf, lo_mf, hi_mf = rev.paired_bootstrap_diff(y_test, dc_mat, mf_mat)
    d_prev, lo_prev, hi_prev = rev.paired_bootstrap_diff(y_test, dc_mat, prev_dc_mat)

    summary = {
        "best": {k: best[k] for k in ("lr", "epochs", "schedule", "eta_min", "val_rmse", "val_bias", "dead_latent")},
        "runs": ckpt["runs"],
        "seed_stats": seed_stats,
        "test_rmse_mean": round(float(np.mean(rmses)), 5),
        "test_rmse_sd": round(float(np.std(rmses, ddof=1)), 5),
        "test_mae_mean": round(float(np.mean(maes)), 5),
        "test_mae_sd": round(float(np.std(maes, ddof=1)), 5),
        "vs_mf_delta": round(d_mf, 5),
        "vs_mf_ci": [round(lo_mf, 5), round(hi_mf, 5)],
        "vs_prev_deepconn_delta": round(d_prev, 5),
        "vs_prev_deepconn_ci": [round(lo_prev, 5), round(hi_prev, 5)],
        "decomposition_seed42": decomp_seed42,
        "test_preds": {str(s): [round(float(x), 5) for x in seed_preds[s]] for s in rev.SEEDS},
    }
    OUT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== DEEPCONN-ONLY LR+COSINE SUMMARY ===", flush=True)
    print(f"Selected: lr={best['lr']}, epochs={best['epochs']}, val_rmse={best['val_rmse']:.5f} (prev val=0.69317)", flush=True)
    print(f"Test RMSE: {summary['test_rmse_mean']:.5f} ± {summary['test_rmse_sd']:.5f} (prev: 0.68746 ± 0.00556, MF: 0.68069 ± 0.00027)", flush=True)
    print(f"Test MAE : {summary['test_mae_mean']:.5f} ± {summary['test_mae_sd']:.5f} (prev: 0.52460 ± 0.00850, MF: 0.51723 ± 0.00015)", flush=True)
    print(f"vs MF    : {d_mf:+.5f} [{lo_mf:+.5f}, {hi_mf:+.5f}]", flush=True)
    print(f"vs prevDC: {d_prev:+.5f} [{lo_prev:+.5f}, {hi_prev:+.5f}]", flush=True)


if __name__ == "__main__":
    main()
