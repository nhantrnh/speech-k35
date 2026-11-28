"""THAI-SER (paper/PLAN_C.md): write the selected utterances as 16 kHz mono wav + a manifest.

Reads   code/results/folds_thaiser.csv (script 40: the 8,375 utterances, numbered idx by sorted
        audio_id) and the parquet files of airesearch/thai-ser at the pinned revision, over HTTP
        range requests: per file the footer and the small metadata columns (audio_id, session_id,
        actor_id, majority_emo, room_type) of every row group, then only the audio_id + mic_con
        columns of the row groups that hold a selected utterance. The other three microphones
        (mic_clip, mic_middle, mic_zoom) and the unselected row groups are never downloaded.
Checks  every selected audio_id is in the dataset exactly once (8,375, none missing, none extra)
        and its session, actor, label and mic_con.path agree with folds_thaiser.csv; every clip
        decodes, is not silent and has >= 400 samples at 16 kHz (wav2vec2's first conv needs 400).
        HTTP reads are retried after 30, 60, 120, 240 s (any error but a failed check); when one
        worker thread fails, the others stop at their next read and the script exits non-zero.
Writes  <THAISER_DIR>/wavs/<audio_id without .flac>.wav   16 kHz mono PCM_16 (channel mean,
        soxr_hq resampling through librosa); the source is FLAC, 44.1 kHz, 16 bit, 2 identical
        channels (checked on row group 0; the script counts any clip whose channels differ)
        <THAISER_DIR>/manifest.csv in the row order of folds_thaiser.csv, columns
          idx, audio_id, wav_path (relative to THAISER_DIR), speaker_id, session_id, emotion,
          gender (actor_gender lower-cased: male/female, as ViSEC), duration (s, at 16 kHz),
          accent = "thai" for every row: a placeholder, THAI-SER has no accent label;
          finetune_common.py only requires the column (it is copied into the prediction files)
Env     THAISER_DIR  output directory (default <repo>/data_thaiser, the one finetune_common reads)
        LIMIT=N      only the first N utterances by idx (smoke test; the manifest then has N rows
                     and finetune_common's length check refuses it, on purpose); needs THAISER_DIR
                     set explicitly, so a smoke test never replaces data_thaiser/manifest.csv
        HF_TOKEN     used for the Hub requests if set (higher rate limits); never printed
        PLAN_ONLY=1  read the metadata, run the checks, print the download estimate, write nothing
Run     python code/scripts/41_thaiser_prepare.py   (Kaggle: make_kernel.py option "prep")
        WORKERS      parquet files read in parallel (default 8)
Cost    metadata pass: 29 footers + small columns, 2.5 MB but ~350 small requests (4 min serial
        from Vietnam, hence the threads). Full run: 4.53 GB of audio_id + mic_con column chunks
        (228 of the 290 row groups hold a selected utterance; the whole dataset is 12.7 GB), the
        exact figure is printed before downloading; written as about 1.3 GB of wav. Network-bound,
        no GPU; on Kaggle probably 5-15 min (not measured).
"""
import collections
import io
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import librosa
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfFileSystem

REPO, REVISION = "airesearch/thai-ser", "382232b5d45cbca5da82efe841e66e2b213713ae"
MIC = "mic_con"  # the microphone named in audio_id ("s001_con_actor001_...")
LABELS = {"Neutral": "neutral", "Angry": "angry", "Happy": "happy", "Sad": "sad"}  # as script 40
META = ["audio_id", "session_id", "actor_id", "majority_emo", "room_type"]
SR, MIN_SAMPLES = 16000, 400
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDS_CSV = os.path.join(CODE_DIR, "results", "folds_thaiser.csv")
OUT_DIR = os.environ.get("THAISER_DIR", os.path.join(os.path.dirname(CODE_DIR), "data_thaiser"))
LIMIT = int(os.environ.get("LIMIT", 0))
PLAN_ONLY = os.environ.get("PLAN_ONLY") == "1"
N_EXPECTED = 8375
WORKERS = int(os.environ.get("WORKERS", 8))  # parquet files read in parallel
RETRY_WAIT = (30, 60, 120, 240)  # seconds before the 2nd..5th attempt of one HTTP read
STOP = threading.Event()  # set when a worker fails: the others give up at their next read


class Counted:
    """File wrapper counting the bytes read. The fsspec file is opened with cache_type="none", so
    every read is one HTTP range request and the count is the download (headers aside)."""

    def __init__(self, fh):
        self.fh, self.n = fh, 0

    def read(self, size=-1):
        b = self.fh.read(size)
        self.n += len(b)
        return b

    def __getattr__(self, name):
        return getattr(self.fh, name)


def open_parquet(fs, path):
    fh = Counted(fs.open(path, "rb", cache_type="none"))
    # pre_buffer coalesces the column chunks of one row group read into few range requests
    return pq.ParquetFile(fh, pre_buffer=True), fh


def retry(fn):
    """fn() with retries on any error except a failed check (HTTP, timeouts and truncated reads
    surface as many exception types). Gives up at once when another worker has failed."""
    for k in range(len(RETRY_WAIT) + 1):
        if STOP.is_set():
            raise RuntimeError("stopped: another worker failed")
        try:
            return fn()
        except AssertionError:
            raise
        except Exception as e:
            if k == len(RETRY_WAIT) or STOP.is_set():
                raise
            print(f"  retry in {RETRY_WAIT[k]} s after {type(e).__name__}: {e}", flush=True)
            STOP.wait(RETRY_WAIT[k])


def pmap(fn, items):
    """[fn(x) for x in items] in WORKERS threads; on the first error the other workers stop at
    their next read (STOP) and queued ones are cancelled, then the error is raised."""
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(fn, x) for x in items]
        try:
            for f in as_completed(futs):
                f.result()
        except BaseException:
            STOP.set()
            for f in futs:
                f.cancel()
            raise
    return [f.result() for f in futs]


def chunk_bytes(md, rg, prefixes):
    """Compressed size of the column chunks of row group rg whose path starts with a prefix."""
    r = md.row_group(rg)
    return sum(r.column(c).total_compressed_size for c in range(r.num_columns)
               if r.column(c).path_in_schema.split(".")[0] in prefixes)


def to_16k_mono(raw):
    """FLAC/wav bytes -> (16 kHz mono float32, info dict)."""
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    fmt = sf.info(io.BytesIO(raw))
    info = {"format": f"{fmt.format}/{fmt.subtype}", "sr": sr, "channels": x.shape[1],
            "channels_differ": not all(np.array_equal(x[:, 0], x[:, c]) for c in range(1, x.shape[1]))}
    y = x.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)  # soxr_hq (librosa >= 0.10)
    info["clipped"] = int((np.abs(y) > 1).sum())
    return np.clip(y, -1, 1).astype(np.float32), info


def read_meta(fs, f):
    """Metadata columns of one parquet file (+ row group of each row, mic_con chunk sizes)."""
    pf, fh = open_parquet(fs, f)
    assert MIC in pf.schema_arrow.names, pf.schema_arrow.names
    md = pf.metadata
    tab = pf.read(columns=META + [f"{MIC}.path"])  # the path child only, not the audio bytes
    t = tab.drop_columns([MIC]).to_pandas()
    t["mic_path"] = tab.column(MIC).combine_chunks().field("path").to_pylist()
    t["row_group"] = np.repeat(np.arange(md.num_row_groups), [md.row_group(g).num_rows for g in range(md.num_row_groups)])
    return t, [chunk_bytes(md, g, {"audio_id", MIC}) for g in range(md.num_row_groups)], fh.n


def write_file(fs, f, wanted):
    """Decode and write the selected utterances of one file; wanted = {row group: {audio_id}}."""
    pf, fh = retry(lambda: open_parquet(fs, f))
    rows, infos = {}, []
    for g in sorted(wanted):  # ~100 rows per row group
        t = retry(lambda: pf.read_row_group(g, columns=["audio_id", MIC])).to_pylist()  # checks STOP
        for r in t:
            aid = r["audio_id"]
            if aid not in wanted[g]:
                continue
            a = r[MIC]
            assert a is not None and a["bytes"], f"{aid}: no {MIC} audio"
            assert a["path"] == aid, f"{aid}: {MIC}.path is {a['path']}"
            y, info = to_16k_mono(a["bytes"])
            assert len(y) >= MIN_SAMPLES, f"{aid}: {len(y)} samples at 16 kHz"
            assert np.abs(y).max() > 0, f"{aid}: silent"
            info["rms_db"] = 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)
            rel = os.path.join("wavs", os.path.splitext(aid)[0] + ".wav")
            sf.write(os.path.join(OUT_DIR, rel), y, SR, subtype="PCM_16")
            rows[aid] = {"wav_path": rel, "duration": len(y) / SR}
            infos.append(info)
    print(f"  {os.path.basename(f)}: {len(rows)} utterances, {fh.n / 1e9:.2f} GB", flush=True)
    return rows, infos, fh.n


def main():
    t0 = time.time()
    if LIMIT and not PLAN_ONLY and "THAISER_DIR" not in os.environ:
        sys.exit("LIMIT is a smoke test: set THAISER_DIR to a test directory, so the real "
                 "data_thaiser/manifest.csv is never overwritten by a partial one")
    folds = pd.read_csv(FOLDS_CSV)
    assert len(folds) == N_EXPECTED and (folds.idx.values == np.arange(len(folds))).all()
    assert folds.audio_id.is_unique and folds.audio_id.is_monotonic_increasing
    fs = HfFileSystem(token=os.environ.get("HF_TOKEN") or None)  # None: the default login, if any
    print(f"HF token: {'from HF_TOKEN' if os.environ.get('HF_TOKEN') else 'none (anonymous)'}", flush=True)
    files = sorted(fs.glob(f"datasets/{REPO}@{REVISION}/data/*.parquet"))
    assert len(files) == 29, files

    # 1. metadata pass: which row group holds every utterance, + cross-check (files in parallel:
    #    the small range requests are latency-bound)
    parts = pmap(lambda f: retry(lambda: read_meta(fs, f)), files)
    where, plan_bytes = {}, {}
    for f, (t, sizes, _) in zip(files, parts):
        for aid, g in zip(t.audio_id, t.row_group):
            assert aid not in where, f"{aid} appears twice in the dataset"
            where[aid] = (f, g)
        plan_bytes.update({(f, g): n for g, n in enumerate(sizes)})
    meta = pd.concat([p[0] for p in parts], ignore_index=True).set_index("audio_id")
    meta_dl = sum(p[2] for p in parts)
    missing = set(folds.audio_id) - set(where)
    assert not missing, f"{len(missing)} selected utterances not in the dataset, e.g. {sorted(missing)[:3]}"
    m = meta.loc[folds.audio_id]
    assert (m.session_id.values == folds.session_id.values).all(), "session_id differs from folds file"
    assert (m.actor_id.astype(int).values == folds.speaker_id.values).all(), "actor_id differs from folds file"
    assert (m.majority_emo.map(LABELS).values == folds.emotion.values).all(), "label differs from folds file"
    assert (m.room_type != "zoom").all()
    assert (m.mic_path.values == folds.audio_id.values).all(), f"{MIC}.path differs from audio_id"
    print(f"metadata: {len(meta)} rows in {len(files)} files ({meta_dl / 1e6:.1f} MB read); "
          f"all {len(folds)} selected utterances found once, session/actor/label/{MIC}.path agree", flush=True)

    sel = folds.head(LIMIT) if LIMIT else folds
    groups = collections.defaultdict(set)
    for aid in sel.audio_id:
        groups[where[aid]].add(aid)
    full_groups = {where[a] for a in folds.audio_id}
    print(f"download estimate (audio_id + {MIC} column chunks): this run {len(groups)} row groups, "
          f"{sum(plan_bytes[k] for k in groups) / 1e9:.3f} GB; full run {len(full_groups)}/{len(plan_bytes)} "
          f"row groups, {sum(plan_bytes[k] for k in full_groups) / 1e9:.2f} GB "
          f"(all four microphones, every row: {sum(fs.info(f)['size'] for f in files) / 1e9:.1f} GB)", flush=True)
    if PLAN_ONLY:
        return

    # 2. audio pass: one row group at a time, only the selected rows; files in parallel
    os.makedirs(os.path.join(OUT_DIR, "wavs"), exist_ok=True)
    todo = sorted({k[0] for k in groups})
    by_file = {f: {g: groups[(f, g)] for (ff, g) in groups if ff == f} for f in todo}
    rows, infos, dl = {}, [], 0
    for r, inf, n in pmap(lambda f: write_file(fs, f, by_file[f]), todo):
        rows.update(r)
        infos += inf
        dl += n
    assert set(rows) == set(sel.audio_id), "written utterances differ from the selection"

    # 3. manifest in the order of folds_thaiser.csv
    man = sel[["idx", "audio_id"]].copy()
    man["wav_path"] = [rows[a]["wav_path"] for a in man.audio_id]
    man["speaker_id"] = sel.speaker_id.values
    man["session_id"] = sel.session_id.values
    man["emotion"] = sel.emotion.values
    man["gender"] = sel.actor_gender.str.lower().values
    assert man.gender.isin({"male", "female"}).all(), sel.actor_gender.unique()
    man["accent"] = "thai"  # placeholder: THAI-SER has no accent label
    man["duration"] = [rows[a]["duration"] for a in man.audio_id]
    man.to_csv(os.path.join(OUT_DIR, "manifest.csv"), index=False)

    d, info = man.duration, pd.DataFrame(infos)
    print(f"\nwrote {len(man)} wavs + {os.path.join(OUT_DIR, 'manifest.csv')}  "
          f"downloaded {dl / 1e9:.3f} GB  {time.time() - t0:.0f}s")
    print("source:", info.format.value_counts().to_dict(), "sr", info.sr.value_counts().to_dict(),
          "channels", info.channels.value_counts().to_dict(),
          f"clips whose channels differ: {int(info.channels_differ.sum())}",
          f"clips with resampled samples > 1 (clipped): {int((info.clipped > 0).sum())}")
    print(f"RMS dBFS: min {info.rms_db.min():.1f}  median {info.rms_db.median():.1f}  max {info.rms_db.max():.1f}")
    print(f"duration s: min {d.min():.3f}  median {d.median():.2f}  max {d.max():.2f}  total {d.sum() / 3600:.2f} h; "
          f"< 3 s: {(d < 3).mean():.1%}; < 1 s: {(d < 1).mean():.1%}; < 0.1 s: {int((d < 0.1).sum())}")
    print(man.groupby("emotion").duration.describe()[["count", "min", "50%", "max"]].round(2))


if __name__ == "__main__":
    main()
