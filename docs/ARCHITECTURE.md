# Architecture

The system follows a three-branch multimodal design.

## 1. Visual Branch

`VisualFeatureExtractor` samples video frames with OpenCV. When MediaPipe is installed, it extracts face mesh landmarks and pools them across frames. If no face is detected, the extractor falls back to grayscale histogram and image-statistic features so the pipeline can still run.

## 2. Audio Branch

`AudioFeatureExtractor` loads speech audio with librosa and builds compact descriptors from MFCC statistics, chroma, RMS energy, and zero-crossing rate. These features capture useful prosodic signals associated with emotional tone.

## 3. Text Branch

`TextFeatureExtractor` can transcribe media using Whisper and encode the transcript with a Hugging Face transformer. The encoded text vector captures semantic cues such as positive, negative, surprised, or fearful language.

## 4. Fusion Network

Each modality is projected through its own PyTorch encoder. The resulting embeddings are concatenated and classified by a fusion MLP.

```text
visual vector -> visual encoder ┐
audio vector  -> audio encoder  ├-> concat -> fusion classifier -> emotion class
text vector   -> text encoder   ┘
```

## 5. Training and Evaluation

Training uses cross-entropy loss and AdamW optimization. Evaluation reports accuracy, macro precision, macro recall, macro F1-score, and a confusion matrix.

The synthetic mode creates class-centered multimodal vectors so the code can be tested without downloading large datasets or pretrained models.

