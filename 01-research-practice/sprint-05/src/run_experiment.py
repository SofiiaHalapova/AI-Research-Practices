"""Sprint 5 main experiment runner: executes remaining seeds (123, 2026), reuses Sprint 4 pilot (seed=42),
validates completeness/integrity, computes summary statistics, per-attack EER, and generates plots."""

import hashlib
import json
import platform
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SPRINT4_DIR = Path(__file__).resolve().parents[2] / "sprint-04"
sys.path.insert(0, str(SPRINT4_DIR / "src"))

from dataset import build_asvspoof_datasets  # noqa: E402
from metrics import compute_degradation, compute_eer, compute_macro_f1, compute_roc_auc  # noqa: E402
from models import build_model  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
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


@torch.no_grad()
def evaluate_split(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    y_true, scores, attacks = [], [], []
    for wav, label, atk in loader:
        wav = wav.to(device, non_blocking=True)
        logits = model(wav)
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        y_true.extend(label.numpy().tolist())
        scores.extend(probs.tolist())
        attacks.extend(list(atk))
    return np.asarray(y_true), np.asarray(scores), attacks


def compute_per_attack_eer(y_true: np.ndarray, scores: np.ndarray, attacks: list) -> dict:
    bonafide_mask = y_true == 0
    bonafide_y = y_true[bonafide_mask]
    bonafide_s = scores[bonafide_mask]
    out = {}
    for atk in sorted({a for a, y in zip(attacks, y_true) if y == 1}):
        atk_mask = np.array([a == atk for a in attacks])
        y_sub = np.concatenate([bonafide_y, y_true[atk_mask]])
        s_sub = np.concatenate([bonafide_s, scores[atk_mask]])
        eer, _ = compute_eer(y_sub, s_sub)
        out[atk] = eer
    return out


def generate_plots(df: pd.DataFrame, out_dir: Path) -> None:
    models = ["cqt_lcnn", "aasist_l", "wav2vec2_linear"]
    labels = ["CQT-LCNN\n(Baseline)", "AASIST-L\n(Raw)", "Wav2Vec 2.0\n(SSL)"]
    x = np.arange(len(models))
    width = 0.35

    # RQ1: Seen vs Unseen EER
    seen_means = [df[df["model"] == m]["eer_seen"].mean() for m in models]
    seen_stds = [df[df["model"] == m]["eer_seen"].std(ddof=1) for m in models]
    unseen_means = [df[df["model"] == m]["eer_unseen"].mean() for m in models]
    unseen_stds = [df[df["model"] == m]["eer_unseen"].std(ddof=1) for m in models]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, seen_means, width, yerr=seen_stds, capsize=4, label="Seen (dev)")
    ax.bar(x + width / 2, unseen_means, width, yerr=unseen_stds, capsize=4, label="Unseen (eval)")
    ax.set_ylabel("EER (%) [нижче — краще]")
    ax.set_title("RQ1: Якість виявлення (EER, mean ± std за 3 seed)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "rq1_quality.png", dpi=150)
    plt.close(fig)

    # RQ2: Degradation Delta EER and Delta F1
    deer_means = [df[df["model"] == m]["delta_eer"].mean() for m in models]
    deer_stds = [df[df["model"] == m]["delta_eer"].std(ddof=1) for m in models]
    df1_means = [df[df["model"] == m]["delta_f1"].mean() for m in models]
    df1_stds = [df[df["model"] == m]["delta_f1"].std(ddof=1) for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax1.bar(x, deer_means, yerr=deer_stds, capsize=4, color="tab:orange")
    ax1.set_ylabel("ΔEER (%) [більше — сильніша деградація]")
    ax1.set_title("RQ2: Деградація EER (unseen − seen)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x, df1_means, yerr=df1_stds, capsize=4, color="tab:red")
    ax2.set_ylabel("Δmacro-F1 [більше — сильніша деградація]")
    ax2.set_title("RQ2: Деградація macro-F1 (seen − unseen)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "rq2_degradation.png", dpi=150)
    plt.close(fig)

    # RQ3: Variability across seeds
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, m in enumerate(models):
        sub = df[df["model"] == m].sort_values("seed")
        ax.scatter([i] * len(sub), sub["delta_eer"], s=60, zorder=3)
        for _, r in sub.iterrows():
            ax.annotate(f"s={int(r['seed'])}", (i + 0.05, r["delta_eer"]), fontsize=8)
    ax.set_ylabel("ΔEER (%)")
    ax.set_title("RQ3: Розкид деградації ΔEER за 3 random seed")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "rq3_variability.png", dpi=150)
    plt.close(fig)


def main() -> None:
    config = json.loads((SPRINT4_DIR / "configs" / "pilot_config.json").read_text(encoding="utf-8"))
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = SPRINT4_DIR / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Reuse Sprint 4 pilot (seed=42) without duplication
    pilot_df = pd.read_csv(SPRINT4_DIR / "results" / "pilot_results.csv")
    measurements = pilot_df.to_dict(orient="records")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = SPRINT4_DIR / config["data_root"]
    train_ds, dev_ds, eval_ds = build_asvspoof_datasets(data_root, target_samples=int(config["target_samples"]))
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True, num_workers=0, pin_memory=True)
    dev_loader = DataLoader(dev_ds, batch_size=config["batch_size"], shuffle=False, num_workers=0, pin_memory=True)
    eval_loader = DataLoader(eval_ds, batch_size=config["batch_size"], shuffle=False, num_workers=0, pin_memory=True)

    per_attack_rows = []
    # Also compute per-attack EER for pilot seed=42 from saved checkpoints
    for model_name in config["models"]:
        ckpt_42 = ckpt_dir / f"{model_name}_seed42.pt"
        model = build_model(model_name, config).to(device)
        model.load_state_dict(torch.load(ckpt_42, map_location=device))
        y_eval, s_eval, atks = evaluate_split(model, eval_loader, device)
        for atk, eer_val in compute_per_attack_eer(y_eval, s_eval, atks).items():
            per_attack_rows.append({"model": model_name, "seed": 42, "attack": atk, "eer": eer_val})

    # Run remaining seeds (123, 2026)
    remaining_seeds = [int(s) for s in config["seeds"] if int(s) != int(config["pilot_seed"])]
    for seed in remaining_seeds:
        for model_name in config["models"]:
            set_seed(seed)
            best_ckpt = ckpt_dir / f"{model_name}_seed{seed}.pt"
            model = build_model(model_name, config).to(device)
            if not best_ckpt.exists():
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
                )
                criterion = nn.CrossEntropyLoss()
                best_dev_eer = float("inf")
                for epoch in range(1, int(config["epochs"]) + 1):
                    model.train()
                    for wav, label, _ in train_loader:
                        wav, label = wav.to(device, non_blocking=True), label.to(device, non_blocking=True)
                        optimizer.zero_grad()
                        loss = criterion(model(wav), label)
                        loss.backward()
                        optimizer.step()
                    y_dev, s_dev, _ = evaluate_split(model, dev_loader, device)
                    dev_eer, _ = compute_eer(y_dev, s_dev)
                    if dev_eer < best_dev_eer:
                        best_dev_eer = dev_eer
                        torch.save(model.state_dict(), best_ckpt)

            model.load_state_dict(torch.load(best_ckpt, map_location=device))
            y_dev, s_dev, _ = evaluate_split(model, dev_loader, device)
            eer_seen, dev_thr = compute_eer(y_dev, s_dev)
            f1_seen = compute_macro_f1(y_dev, s_dev, dev_thr)
            auc_seen = compute_roc_auc(y_dev, s_dev)

            y_eval, s_eval, atks = evaluate_split(model, eval_loader, device)
            eer_unseen, _ = compute_eer(y_eval, s_eval)
            f1_unseen = compute_macro_f1(y_eval, s_eval, dev_thr)
            auc_unseen = compute_roc_auc(y_eval, s_eval)
            deg = compute_degradation(eer_seen, eer_unseen, f1_seen, f1_unseen)

            measurements.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "eer_seen": eer_seen,
                    "eer_unseen": eer_unseen,
                    "delta_eer": deg["delta_eer"],
                    "f1_seen": f1_seen,
                    "f1_unseen": f1_unseen,
                    "delta_f1": deg["delta_f1"],
                    "auc_seen": auc_seen,
                    "auc_unseen": auc_unseen,
                }
            )
            for atk, eer_val in compute_per_attack_eer(y_eval, s_eval, atks).items():
                per_attack_rows.append({"model": model_name, "seed": seed, "attack": atk, "eer": eer_val})
            pd.DataFrame(measurements).to_csv(out_dir / "measurements.csv", index=False)

    df = pd.DataFrame(measurements)
    assert len(df) == 9, f"Expected 9 rows (3 models x 3 seeds), got {len(df)}"
    assert not df.duplicated(subset=["model", "seed"]).any(), "Duplicate (model, seed) found"
    df.to_csv(out_dir / "measurements.csv", index=False)

    per_atk_df = pd.DataFrame(per_attack_rows)
    per_atk_df.to_csv(out_dir / "per_attack_eer.csv", index=False)

    summary = df.groupby("model")[
        ["eer_seen", "eer_unseen", "delta_eer", "f1_seen", "f1_unseen", "delta_f1", "auc_seen", "auc_unseen"]
    ].agg(["mean", lambda s: s.std(ddof=1), "min", "max"])
    summary.to_csv(out_dir / "summary.csv")

    generate_plots(df, out_dir)

    ckpt_hashes = {
        f"{m}_seed{s}.pt": sha256_file(ckpt_dir / f"{m}_seed{s}.pt")
        for m in config["models"]
        for s in config["seeds"]
    }
    manifest = {
        "sprint": 5,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "measurement_rows": len(df),
        "pilot_reused_once": True,
        "checkpoint_sha256": ckpt_hashes,
        "files": [
            "measurements.csv",
            "summary.csv",
            "per_attack_eer.csv",
            "rq1_quality.png",
            "rq2_degradation.png",
            "rq3_variability.png",
        ],
    }
    (out_dir / "results_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Sprint 5 experiment complete! Rows:", len(df))


if __name__ == "__main__":
    main()
