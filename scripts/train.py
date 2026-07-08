from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from emotion_recognition.data.dataset import FeatureConfig, MultimodalEmotionDataset, SyntheticEmotionDataset, load_metadata
from emotion_recognition.models.fusion import MultimodalFusionClassifier
from emotion_recognition.training import run_epoch, save_checkpoint
from emotion_recognition.utils.config import ensure_dir, load_config
from emotion_recognition.utils.seed import set_seed


def build_dataset(config: dict, synthetic: bool):
    labels = config["data"]["labels"]
    feature_config = FeatureConfig(
        visual_dim=config["features"]["visual_dim"],
        audio_dim=config["features"]["audio_dim"],
        text_dim=config["features"]["text_dim"],
        max_video_frames=config["features"]["max_video_frames"],
        whisper_model=config["features"]["whisper_model"],
        text_model=config["features"]["text_model"],
    )
    if synthetic:
        return SyntheticEmotionDataset(
            samples=config["data"]["synthetic_samples"],
            labels=labels,
            visual_dim=feature_config.visual_dim,
            audio_dim=feature_config.audio_dim,
            text_dim=feature_config.text_dim,
            seed=config["project"]["seed"],
        )
    metadata = load_metadata(config["data"]["metadata_csv"])
    required = {"video_path", "audio_path", "text", "label"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"Metadata CSV is missing columns: {sorted(missing)}")
    return MultimodalEmotionDataset(metadata, labels, feature_config, load_text_models=True)


def split_targets(config: dict, dataset, synthetic: bool) -> list[int]:
    if synthetic:
        return [int(label) for label in dataset.y]
    metadata = load_metadata(config["data"]["metadata_csv"])
    label_to_id = {label: index for index, label in enumerate(config["data"]["labels"])}
    return [label_to_id[str(label)] for label in metadata["label"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multimodal emotion recognition model.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic", action="store_true", help="Use generated features for a fast smoke test.")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["project"]["seed"])
    labels = config["data"]["labels"]
    dataset = build_dataset(config, args.synthetic)

    indices = list(range(len(dataset)))
    targets = split_targets(config, dataset, args.synthetic)
    train_idx, val_idx = train_test_split(
        indices,
        test_size=config["data"]["validation_split"],
        random_state=config["project"]["seed"],
        stratify=targets,
    )

    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultimodalFusionClassifier(
        visual_dim=config["features"]["visual_dim"],
        audio_dim=config["features"]["audio_dim"],
        text_dim=config["features"]["text_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        fusion_dim=config["model"]["fusion_dim"],
        num_classes=len(labels),
        dropout=config["model"]["dropout"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    checkpoint_dir = ensure_dir(config["training"]["checkpoint_dir"])
    best_f1 = -1.0
    for epoch in range(1, config["training"]["epochs"] + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics = run_epoch(model, val_loader, criterion, None, device)
        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} train_f1={train_metrics.f1:.4f} | "
            f"val_loss={val_loss:.4f} val_f1={val_metrics.f1:.4f}"
        )
        if val_metrics.f1 > best_f1:
            best_f1 = val_metrics.f1
            save_checkpoint(checkpoint_dir / "best_model.pt", model, labels, config, val_metrics)

    print(f"Best validation F1: {best_f1:.4f}")
    print(f"Saved checkpoint: {checkpoint_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
