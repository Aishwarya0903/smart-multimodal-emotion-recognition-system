# Smart Multimodal Emotion Recognition System

A PyTorch-based multimodal emotion recognition project that combines facial expression cues, speech/audio features, and transcribed text to classify human emotions from audio-visual inputs.

## Tech Stack

- Python
- PyTorch
- OpenCV
- MediaPipe
- OpenAI Whisper
- Hugging Face Transformers
- scikit-learn

## Features

- Extracts facial landmark and face-region features from video frames using OpenCV and MediaPipe.
- Extracts speech/audio features from synchronized audio streams.
- Transcribes speech using OpenAI Whisper.
- Encodes transcribed text using Hugging Face transformer models.
- Fuses visual, audio, and text embeddings in a PyTorch neural network.
- Trains and evaluates emotion classifiers with accuracy, precision, recall, and F1-score.
- Includes a synthetic-data mode so the full pipeline can be smoke-tested without downloading a dataset.

## Project Structure

```text
smart-multimodal-emotion-recognition-system/
├── configs/
│   └── default.yaml
├── data/
│   └── README.md
├── notebooks/
│   └── README.md
├── scripts/
│   ├── evaluate.py
│   ├── predict.py
│   └── train.py
├── src/
│   └── emotion_recognition/
│       ├── data/
│       ├── features/
│       ├── models/
│       └── utils/
├── tests/
├── requirements.txt
└── README.md
```

## Supported Emotions

The default configuration uses:

- angry
- disgust
- fear
- happy
- neutral
- sad
- surprise

You can customize labels in `configs/default.yaml`.

## Quick Start

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run a smoke training job

This uses synthetic vectors to verify the PyTorch model, metrics, checkpoints, and CLI flow.

```bash
python scripts/train.py --config configs/default.yaml --synthetic
```

### 4. Evaluate a checkpoint

```bash
python scripts/evaluate.py --config configs/default.yaml --checkpoint artifacts/checkpoints/best_model.pt --synthetic
```

### 5. Predict emotion from a video

```bash
python scripts/predict.py --config configs/default.yaml --checkpoint artifacts/checkpoints/best_model.pt --video path/to/video.mp4
```

## Dataset Format

For real training, create a metadata CSV with this format:

```csv
video_path,audio_path,text,label
data/raw/sample_001.mp4,data/raw/sample_001.wav,"I am really happy today",happy
data/raw/sample_002.mp4,data/raw/sample_002.wav,"I cannot believe this happened",surprise
```

Expected columns:

- `video_path`: path to the video file.
- `audio_path`: optional path to extracted audio. If missing, prediction scripts can transcribe directly from the video when Whisper supports the file.
- `text`: optional transcript. If missing during inference, Whisper is used.
- `label`: emotion label.

Recommended public datasets to adapt:

- RAVDESS
- CREMA-D
- MELD
- IEMOCAP
- FER2013 for face-only pretraining

## Model Overview

The system uses three modality encoders:

1. **Visual branch**: face landmarks and frame statistics.
2. **Audio branch**: compact speech descriptors such as RMS energy, zero-crossing rate, and spectral-style summary features.
3. **Text branch**: transformer-derived text embeddings.

The embeddings are projected into a shared latent space, concatenated, and passed through a fusion classifier.

```text
Video Frames ── OpenCV + MediaPipe ── Visual Features ┐
Audio Signal ── Speech Feature Extractor ─────────────┼── Fusion Network ── Emotion
Speech/Text ── Whisper + Transformers ────────────────┘
```

## Training Details

The training script supports:

- configurable batch size, learning rate, and epochs;
- missing modality handling;
- weighted cross-entropy support;
- checkpoint saving;
- validation metrics;
- synthetic smoke tests.

## Evaluation Metrics

The evaluation script reports:

- accuracy
- macro precision
- macro recall
- macro F1-score
- confusion matrix

## Resume Bullets

- Developed a multimodal deep learning system that combines facial expressions, speech signals, and transcribed text to recognize human emotions using PyTorch-based neural networks.
- Built a multimodal feature fusion pipeline integrating OpenCV, MediaPipe, Whisper, and transformer models to improve emotion recognition accuracy from synchronized audio-visual inputs.
- Trained and evaluated emotion classification models using data augmentation, feature extraction, and performance metrics including accuracy, precision, recall, and F1-score.

## Notes

Large pretrained models and datasets are intentionally not committed to this repository. Checkpoints, extracted features, and raw media files should be stored under `artifacts/` or `data/` and ignored by Git.

