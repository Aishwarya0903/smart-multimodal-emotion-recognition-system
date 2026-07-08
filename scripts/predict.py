from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from emotion_recognition.features.audio import AudioFeatureExtractor
from emotion_recognition.features.text import TextFeatureExtractor
from emotion_recognition.features.visual import VisualFeatureExtractor
from emotion_recognition.models.fusion import MultimodalFusionClassifier
from emotion_recognition.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict emotion from video/audio/text inputs.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--audio", default=None)
    parser.add_argument("--text", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    labels = config["data"]["labels"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    visual_extractor = VisualFeatureExtractor(config["features"]["visual_dim"], config["features"]["max_video_frames"])
    audio_extractor = AudioFeatureExtractor(config["features"]["audio_dim"])
    text_extractor = TextFeatureExtractor(
        feature_dim=config["features"]["text_dim"],
        text_model_name=config["features"]["text_model"],
        whisper_model_name=config["features"]["whisper_model"],
        load_models=True,
    )

    text = args.text or text_extractor.transcribe(args.audio or args.video)
    visual = torch.tensor(visual_extractor.extract(args.video), dtype=torch.float32).unsqueeze(0).to(device)
    audio = torch.tensor(audio_extractor.extract(args.audio), dtype=torch.float32).unsqueeze(0).to(device)
    text_features = torch.tensor(text_extractor.encode(text), dtype=torch.float32).unsqueeze(0).to(device)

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
    model.eval()

    with torch.no_grad():
        probs = torch.softmax(model(visual, audio, text_features), dim=1).cpu().numpy().flatten()

    best_index = int(probs.argmax())
    print(f"transcript: {text}")
    print(f"predicted_emotion: {labels[best_index]}")
    print(f"confidence: {probs[best_index]:.4f}")


if __name__ == "__main__":
    main()

