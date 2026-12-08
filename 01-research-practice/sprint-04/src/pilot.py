"""Reproducible Pilot Experiment runner for Sprint 4 (seed=42, no test-set tuning)."""

import argparse
import json
import platform
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import build_asvspoof_datasets
from metrics import compute_degradation, compute_eer, compute_macro_f1, compute_roc_auc
from models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate_split(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    y_true, scores = [], []
    for wav, label, _ in loader:
        wav = wav.to(device)
        logits = model(wav)
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        y_true.extend(label.numpy().tolist())
        scores.extend(probs.tolist())
    return np.asarray(y_true), np.asarray(scores)


def run_pilot(config_path: Path, resume: bool = False) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(config["pilot_seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(config["output_dir"])
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds, dev_ds, eval_ds = build_asvspoof_datasets(
        Path(config["data_root"]), target_samples=int(config["target_samples"])
    )
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=config["batch_size"], shuffle=False)
    eval_loader = DataLoader(eval_ds, batch_size=config["batch_size"], shuffle=False)

    rows = []
    for model_name in config["models"]:
        set_seed(seed)
        model = build_model(model_name, config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
        )
        criterion = nn.CrossEntropyLoss()

        best_dev_eer = float("inf")
        best_ckpt = ckpt_dir / f"{model_name}_seed{seed}.pt"

        if not (resume and best_ckpt.exists()):
            for epoch in range(1, int(config["epochs"]) + 1):
                model.train()
                for wav, label, _ in train_loader:
                    wav, label = wav.to(device), label.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(wav), label)
                    loss.backward()
                    optimizer.step()

                y_dev, s_dev = evaluate_split(model, dev_loader, device)
                dev_eer, _ = compute_eer(y_dev, s_dev)
                if dev_eer < best_dev_eer:
                    best_dev_eer = dev_eer
                    torch.save(model.state_dict(), best_ckpt)

        model.load_state_dict(torch.load(best_ckpt, map_location=device))
        y_dev, s_dev = evaluate_split(model, dev_loader, device)
        eer_seen, dev_thr = compute_eer(y_dev, s_dev)
        f1_seen = compute_macro_f1(y_dev, s_dev, dev_thr)
        auc_seen = compute_roc_auc(y_dev, s_dev)

        y_eval, s_eval = evaluate_split(model, eval_loader, device)
        eer_unseen, _ = compute_eer(y_eval, s_eval)
        f1_unseen = compute_macro_f1(y_eval, s_eval, dev_thr)
        auc_unseen = compute_roc_auc(y_eval, s_eval)

        deg = compute_degradation(eer_seen, eer_unseen, f1_seen, f1_unseen)
        rows.append(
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

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "pilot_results.csv", index=False)
    manifest = {
        "sprint": 4,
        "pilot_seed": seed,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "config": config,
        "results_file": "pilot_results.csv",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/pilot_config.json"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_pilot(args.config, resume=args.resume)
