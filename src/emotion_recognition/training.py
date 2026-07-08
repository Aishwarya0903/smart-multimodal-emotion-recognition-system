from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from emotion_recognition.utils.metrics import ClassificationReport, compute_metrics


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, ClassificationReport]:
    is_train = optimizer is not None
    model.train(is_train)
    losses: list[float] = []
    y_true: list[int] = []
    y_pred: list[int] = []

    for batch in tqdm(loader, leave=False):
        visual = batch["visual"].to(device)
        audio = batch["audio"].to(device)
        text = batch["text"].to(device)
        labels = batch["label"].to(device)

        with torch.set_grad_enabled(is_train):
            logits = model(visual, audio, text)
            loss = criterion(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        losses.append(float(loss.item()))
        y_true.extend(labels.detach().cpu().numpy().tolist())
        y_pred.extend(torch.argmax(logits, dim=1).detach().cpu().numpy().tolist())

    metrics = compute_metrics(np.array(y_true), np.array(y_pred))
    return float(np.mean(losses)), metrics


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    labels: list[str],
    config: dict,
    metrics: ClassificationReport,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "labels": labels,
            "config": config,
            "metrics": metrics.__dict__,
        },
        path,
    )

