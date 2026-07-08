# Data Directory

Place dataset files here when training on real audio-visual emotion datasets.

Recommended layout:

```text
data/
├── metadata.csv
├── raw/
│   ├── videos/
│   └── audio/
├── processed/
└── features/
```

`metadata.csv` should contain:

```csv
video_path,audio_path,text,label
data/raw/videos/example.mp4,data/raw/audio/example.wav,"sample transcript",happy
```

Raw datasets are ignored by Git to keep the repository lightweight.

