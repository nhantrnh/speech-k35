"""Extract all ViSEC audio bytes to individual WAV files + a manifest CSV."""
import io
import os

import pandas as pd
import soundfile as sf

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data")
PARQUET = os.path.join(DATA_DIR, "visec", "train-00000-of-00001.parquet")
WAV_DIR = os.path.join(DATA_DIR, "wavs")
MANIFEST = os.path.join(DATA_DIR, "manifest.csv")

os.makedirs(WAV_DIR, exist_ok=True)

df = pd.read_parquet(PARQUET)
print(f"Loaded {len(df)} rows")

rows = []
for i, row in df.iterrows():
    inner_path = row["path"]["path"]
    audio_bytes = row["path"]["bytes"]
    out_name = f"{i:05d}.wav"
    out_path = os.path.join(WAV_DIR, out_name)
    if not os.path.exists(out_path):
        data, sr = sf.read(io.BytesIO(audio_bytes))
        sf.write(out_path, data, sr)
    rows.append(
        {
            "idx": i,
            "wav_path": os.path.join("wavs", out_name),
            "speaker_id": row["speaker_id"],
            "duration": row["duration"],
            "accent": row["accent"],
            "emotion": row["emotion"],
            "emotion_id": row["emotion_id"],
            "gender": row["gender"],
        }
    )
    if (i + 1) % 500 == 0:
        print(f"  extracted {i + 1}/{len(df)}")

manifest = pd.DataFrame(rows)
manifest.to_csv(MANIFEST, index=False)
print(f"Wrote manifest: {MANIFEST} ({len(manifest)} rows)")
print(manifest["emotion"].value_counts())
