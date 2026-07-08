from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from emotion_recognition.data.dataset import FeatureConfig, MultimodalEmotionDataset, SyntheticEmotionDataset, load_metadata
from emotion_recognition.models.fusion import MultimodalFusionClassifier
from emotion_recognition.training import run_epoch
from emotion_recognition.utils.config import load_config
from emotion_recognition.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a multimodal emotion model.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["project"]["seed"])
    labels = config["data"]["labels"]

    if args.synthetic:
        dataset = SyntheticEmotionDataset(
            samples=config["data"]["synthetic_samples"],
            labels=labels,
            visual_dim=config["features"]["visual_dim"],
            audio_dim=config["features"]["audio_dim"],
            text_dim=config["features"]["text_dim"],
            seed=config["project"]["seed"] + 11,
        )
    else:
        feature_config = FeatureConfig(
            visual_dim=config["features"]["visual_dim"],
            audio_dim=config["features"]["audio_dim"],
            text_dim=config["features"]["text_dim"],
            max_video_frames=config["features"]["max_video_frames"],
            whisper_model=config["features"]["whisper_model"],
            text_model=config["features"]["text_model"],
        )
        dataset = MultimodalEmotionDataset(load_metadata(config["data"]["metadata_csv"]), labels, feature_config, load_text_models=True)

    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = MultimodalFusionClassifier(
        visual_dim=config["features"]["visual_dim"],
        audio_dim=config["features"]["audio_dim"],
        text_dim=config["features"]["text_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        fusion_dim=config["model"]["fusion_dim"],
        num_classes=len(labels),
        dropout=config["model"]["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])

    loss, metrics = run_epoch(model, loader, nn.CrossEntropyLoss(), None, device)
    print(f"loss: {loss:.4f}")
    print(f"accuracy: {metrics.accuracy:.4f}")
    print(f"precision: {metrics.precision:.4f}")
    print(f"recall: {metrics.recall:.4f}")
    print(f"f1: {metrics.f1:.4f}")
    print("confusion_matrix:")
    print(np.array(metrics.confusion_matrix))


if __name__ == "__main__":
    main()

