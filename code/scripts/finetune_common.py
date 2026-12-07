"""Shared fine-tuning loop for ViSEC (scripts 17 and 19).

The recipe is the one first used in script 17 for ExHuBERT: random 3 s crops,
class-weighted cross-entropy, AdamW + OneCycle with a higher learning rate for
the new head, 15% of the training speakers held out to pick the best epoch (HOLDOUT below), the
test fold scored once on whole utterances. Folds come from
code/results/folds_visec.csv so every backbone sees the same split.

A model is used through two callables:
  build()                 -> (model, body_params, head_params)
  forward(model, batch)   -> logits;  batch = {"x": waveforms, "len": real lengths, "f0": pitch or
                             None, "idx": manifest idx of each row (numpy; used by script 53)}
Optional: run_cv(..., loss_fn=f, cfg_extra=s): f(logits, labels, batch, class_weight) -> loss
replaces the class-weighted cross-entropy; s is appended to the stored run config.
SCORE=val (pilot runs only): score the validation speakers instead of the test fold and add
"_valscore" to the output name (a pilot never touches the test fold).
"""
import os
import time

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(CODE_DIR, "results")
# DATASET: visec (default; paths and output names as before) | thaiser
# (data in data_thaiser/, folds in code/results/folds_thaiser.csv, "_thaiser" in output names)
DATASET = os.environ.get("DATASET", "visec")
assert DATASET in ("visec", "thaiser")
# THAI-SER recipe: EPOCHS and POOL fixed per encoder (ExHuBERT 4 epochs
# masked_mean, wav2vec2-base 9 epochs unpadded masked_mean). The script defaults (19: EPOCHS=6,
# POOL=mean) are the old ViSEC ones and are not in the output name, so a forgotten variable would
# write a wrong run under the right file name: require both to be given explicitly.
if DATASET == "thaiser":
    _unset = [v for v in ("EPOCHS", "POOL") if not os.environ.get(v)]
    assert not _unset, (f"DATASET=thaiser needs {' and '.join(_unset)} set explicitly "
                        "(ExHuBERT EPOCHS=4 POOL=masked_mean; wav2vec2-base EPOCHS=9 POOL=masked_mean)")
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data" if DATASET == "visec" else f"data_{DATASET}")
# SPLIT: speaker (default: column `fold`) | utt (column `fold_utt`, ViSEC) | cross (THAI-SER only,
# (split fixed 29/11; only the improvised part is separated by content):
# code/results/folds_thaiser_cross.csv from script 44 (cpart = -1 for scripted utterances); fold k
# tests on sfold == k and (cpart == -1 or cpart == k) and trains on sfold != k and
# (cpart == -1 or cpart != k): no shared speaker, session or improvisation situation. Under cross,
# LIMIT takes evenly spaced utterances (so every session group is present) and the run config also
# records the folds file's md5 and the code commit (CODE_COMMIT, set by make_kernel.py, else git).
SPLIT = os.environ.get("SPLIT", "speaker")
assert SPLIT in ("speaker", "utt", "cross")
assert SPLIT != "cross" or DATASET == "thaiser", "SPLIT=cross exists only for DATASET=thaiser"
FOLDS_CSV = os.path.join(RESULTS, f"folds_{DATASET}{'_cross' if SPLIT == 'cross' else ''}.csv")
SR = 16000
CROP = 3 * SR
HOP = 160  # pitch frame hop (10 ms)
CLASSES = ["angry", "happy", "neutral", "sad"]
APP_HOLDOUT = {2, 15}  # speakers kept out of the app model (they make the demo examples)


def env_int(name, default):
    return int(os.environ.get(name, default))


# Fixed-epoch protocol (report 4.5): a fixed number of epochs keeping the last one,
# and several seeds. Defaults keep the course runs as they were (best validation epoch, seed 42).
KEEP = os.environ.get("KEEP", "best")
SEED = env_int("SEED", 42)
assert KEEP in ("best", "last")
# Validation holdout. "seed" (default; every run up to 29/11/2026): 15% of the training speakers
# (THAI-SER: sessions) drawn with the run seed, so two seeds of one model train on different
# speaker subsets. "none": train on every training speaker; only with KEEP=last, where the
# validation set picks nothing (code/results/matched_control.md).
HOLDOUT = os.environ.get("HOLDOUT", "seed")
assert HOLDOUT in ("seed", "none")
assert not (HOLDOUT == "none" and KEEP == "best"), "KEEP=best needs a validation set (HOLDOUT=seed)"
assert SPLIT != "cross" or HOLDOUT == "none", "SPLIT=cross needs HOLDOUT=none (and so KEEP=last)"
SCORE = os.environ.get("SCORE", "test")
assert SCORE in ("test", "val")
assert SCORE == "test" or HOLDOUT == "seed", "SCORE=val needs a validation set (HOLDOUT=seed)"
REQUIRED = {"idx", "wav_path", "speaker_id", "emotion", "gender", "accent"} | (
    {"session_id"} if DATASET == "thaiser" else set())


def run_tag():
    """Output-name suffix for non-default DATASET/SPLIT=cross/KEEP/HOLDOUT/SEED, so a new run never
    resumes an old CSV."""
    return ((f"_{DATASET}" if DATASET != "visec" else "") + ("_cross" if SPLIT == "cross" else "")
            + ("_last" if KEEP == "last" else "")
            + ("_nohold" if HOLDOUT == "none" else "") + (f"_seed{SEED}" if SEED != 42 else "")
            + ("_valscore" if SCORE == "val" else ""))


def file_md5(path):
    import hashlib

    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def code_commit():
    """CODE_COMMIT (set by make_kernel.py: the embedded commit or tree), else the git HEAD here
    ("+dirty" if code/scripts has uncommitted changes), else "unknown"."""
    if os.environ.get("CODE_COMMIT"):
        return os.environ["CODE_COMMIT"]
    import subprocess

    repo = os.path.dirname(CODE_DIR)
    try:
        sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--", "code/scripts"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class Data:
    """Manifest + folds + cached normalised waveforms (and pitch, if asked)."""

    def __init__(self, fe, split=None, limit=0, pitch_norm=None):
        """split: speaker | utt | cross; None = "cross" under SPLIT=cross, else "speaker" (as before,
        script 19 passes no split)."""
        split = split or ("cross" if SPLIT == "cross" else "speaker")
        assert (split == "cross") == (SPLIT == "cross"), f"split={split} with SPLIT={SPLIT}"
        man = pd.read_csv(os.path.join(DATA_DIR, "manifest.csv"))
        folds = pd.read_csv(FOLDS_CSV)
        # fail before any training: missing columns would only crash after a fold has trained
        missing = REQUIRED - set(man.columns)
        assert not missing, f"manifest lacks {sorted(missing)}"
        # idx alone is 0..n-1 in both files, so it cannot catch a reordered manifest: compare the
        # columns the two files share, or folds would land on the wrong utterances (speaker leak)
        assert len(folds) == len(man), "folds file and manifest differ in length"
        for col in ("idx", "speaker_id", "emotion", "session_id", "audio_id"):
            if col in folds and col in man:
                assert (folds[col].values == man[col].values).all(), f"folds file does not match manifest on {col}"
        if split == "cross":
            # fold = the one fold whose test set holds the utterance (its sfold, if scripted or its
            # situation is in part sfold), else -1
            man["sfold"], man["cpart"] = folds.sfold.values, folds.cpart.values
            man["fold"] = np.where((man.cpart == -1) | (man.cpart == man.sfold), man.sfold, -1)
        else:
            man["fold"] = (folds.fold if split == "speaker" else folds.fold_utt).values
        if limit and split == "cross":  # head() would be one session: no fold has train and test
            man = man.iloc[np.linspace(0, len(man) - 1, limit).astype(int)]
        elif limit:
            man = man.head(limit)
        man["label"] = man.emotion.map(CLASSES.index)
        self.man, self.fe, self.cache = man, fe, {}
        self.f0 = pitch_table(man, pitch_norm) if pitch_norm else None

    def wav(self, path):
        if path not in self.cache:
            w, _ = librosa.load(os.path.join(DATA_DIR, path), sr=SR)
            self.cache[path] = self.fe(w, sampling_rate=SR)["input_values"][0].astype(np.float32)
        return self.cache[path]

    def train_batch(self, rows, rng, device):
        """Random 3 s crop (zero-pad shorter clips); pitch cropped at the same place."""
        x = np.zeros((len(rows), CROP), dtype=np.float32)
        lens = np.zeros(len(rows), dtype=np.int64)
        f0 = np.zeros((len(rows), CROP // HOP, 2), dtype=np.float32) if self.f0 is not None else None
        for j, (path, idx) in enumerate(zip(rows.wav_path, rows.idx)):
            w = self.wav(path)
            s = 0
            if len(w) > CROP:
                s = rng.integers(0, len(w) - CROP + 1)
                w = w[s:s + CROP]
            x[j, :len(w)] = w
            lens[j] = len(w)
            if f0 is not None:
                p = self.f0[idx][s // HOP:s // HOP + CROP // HOP]
                f0[j, :len(p)] = p
        return {"x": torch.from_numpy(x).to(device), "len": torch.from_numpy(lens).to(device),
                "f0": None if f0 is None else torch.from_numpy(f0).to(device),
                "idx": rows.idx.to_numpy()}

    def one(self, path, idx, device):
        """Whole utterance, padded to at least 3 s ("len" = real length, for the masked pools)."""
        w = self.wav(path)
        n = max(len(w), CROP)
        x = np.zeros(n, dtype=np.float32)
        x[:len(w)] = w
        out = {"x": torch.from_numpy(x).reshape(1, -1).to(device),
               "len": torch.tensor([len(w)], device=device), "f0": None, "idx": np.array([idx])}
        if self.f0 is not None:
            p = np.zeros((n // HOP, 2), dtype=np.float32)
            src = self.f0[idx][:len(p)]
            p[:len(src)] = src
            out["f0"] = torch.from_numpy(p).unsqueeze(0).to(device)
        return out


def pitch_table(man, norm):
    """F0 per utterance at 10 ms (Praat via parselmouth): array [frames, 2] = (value, voiced).

    norm = "utt": z-score of voiced F0 within the utterance (as PCM, Interspeech 2025);
    norm = "spk": semitones relative to the speaker's median voiced F0 (no labels used).
    """
    import parselmouth

    t0, raw = time.time(), {}
    for r in man.itertuples():
        snd = parselmouth.Sound(os.path.join(DATA_DIR, r.wav_path))
        if snd.sampling_frequency != SR:
            snd = snd.resample(SR)
        pitch = snd.to_pitch(time_step=HOP / SR, pitch_floor=65, pitch_ceiling=700)
        f = pitch.selected_array["frequency"]
        lead = int(round(pitch.xs()[0] * SR / HOP))  # first frame centre -> frame index
        raw[r.idx] = np.concatenate([np.zeros(lead), f])
    print(f"pitch for {len(raw)} utterances in {time.time() - t0:.0f}s", flush=True)
    spk_med = {}
    if norm == "spk":
        for spk, g in man.groupby("speaker_id"):
            v = np.concatenate([raw[i][raw[i] > 0] for i in g.idx])
            spk_med[spk] = np.median(v) if len(v) else 200.0
    out = {}
    for r in man.itertuples():
        f = raw[r.idx]
        voiced = f > 0
        val = np.zeros_like(f)
        if voiced.any():
            if norm == "utt":
                v = f[voiced]
                val[voiced] = (v - v.mean()) / (v.std() + 1e-6)
            else:
                val[voiced] = 12 * np.log2(f[voiced] / spk_med[r.speaker_id]) / 12  # octaves
        out[r.idx] = np.stack([val, voiced.astype(float)], axis=1).astype(np.float32)
    return out


def predict(model, forward, data, rows, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for path, idx in zip(rows.wav_path, rows.idx):
            logits = forward(model, data.one(path, idx, device))
            probs.append(F.softmax(logits.float(), dim=1)[0].cpu().numpy())
    return np.stack(probs)


def train(model, body, head, forward, data, train_rows, val_rows, rng, device,
          epochs, batch, lr, head_lr, tag="", keep="best", loss_fn=None):
    """Train; keep the epoch with the best validation UA, or the last epoch when keep="last"
    or there is no validation set. Returns the validation UA of the kept epoch."""
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": head_lr}],
                            weight_decay=0.01)
    steps = epochs * int(np.ceil(len(train_rows) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, head_lr], total_steps=steps,
                                                pct_start=0.1)
    counts = np.bincount(train_rows.label, minlength=len(CLASSES))
    weight = torch.tensor(len(train_rows) / (len(CLASSES) * np.maximum(counts, 1)),
                          dtype=torch.float32, device=device)
    best_ua, best_state, t0 = -1.0, None, time.time()
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(train_rows))
        losses = []
        for b in range(0, len(order), batch):
            rows = train_rows.iloc[order[b:b + batch]]
            batch_in = data.train_batch(rows, rng, device)
            yb = torch.tensor(rows.label.values, device=device)
            logits = forward(model, batch_in).float()
            loss = (F.cross_entropy(logits, yb, weight=weight) if loss_fn is None
                    else loss_fn(logits, yb, batch_in, weight))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss {tag} epoch {epoch + 1} step {b // batch}")
            losses.append(loss.item())
        val_ua = (balanced_accuracy_score(val_rows.label, predict(model, forward, data, val_rows,
                                                                  device).argmax(axis=1))
                  if len(val_rows) else float("nan"))
        print(f"{tag} epoch {epoch + 1}: loss {np.mean(losses):.3f}  val UA {val_ua:.3f}  "
              f"{time.time() - t0:.0f}s", flush=True)
        if keep == "last" or not len(val_rows) or val_ua > best_ua:
            best_ua = val_ua
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                          if v.dtype.is_floating_point}
    model.load_state_dict(best_state, strict=False)
    return best_ua


def run_cv(build, forward, data, folds, out_csv, rng, device, epochs, batch, lr, head_lr, seed=SEED,
           keep=KEEP, loss_fn=None, cfg_extra=""):
    """Speaker-independent CV; writes one row per test utterance after every fold.

    Both RNGs are reset at the start of every fold, so a fold gets the same validation
    speakers and crop sequence whether it runs alone or after other folds (the reference
    ExHuBERT run used one process per fold). Without this, the validation draw of later
    folds depends on what ran before, and speaker 0 (42% of the data) can land in a
    validation set and halve the training data. Run one fold per process on a 16 GB GPU:
    ExHuBERT does not release all GPU memory between folds."""
    man, all_preds = data.man, []
    # every setting that changes the result, stored with the predictions; a resumed CSV must match
    cfg = (f"dataset={DATASET} epochs={epochs} batch={batch} lr={lr} head_lr={head_lr} keep={keep} "
           f"seed={seed} holdout={HOLDOUT} split={os.environ.get('SPLIT', 'speaker')} "
           f"pool={os.environ.get('POOL', '')} backbone={os.environ.get('BACKBONE', '')} "
           f"pitch={os.environ.get('PITCH', '')}")
    if SCORE == "val":
        cfg += " score=val"
    if cfg_extra:
        cfg += " " + cfg_extra
    if SPLIT == "cross":  # data and code identity: per-fold kernels are merged only if equal (script 45)
        cfg += f" folds_md5={file_md5(FOLDS_CSV)} code={code_commit()}"
    print("config:", cfg, flush=True)
    if os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        if "cfg" in old:
            assert (old.cfg == cfg).all(), f"{out_csv} was made with another config: {old.cfg.iloc[0]}"
        all_preds.append(old)
        folds = [f for f in folds if f not in set(old.fold)]
        print(f"resuming, folds left: {folds}")
    for fold in folds:
        t0 = time.time()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)  # global numpy RNG (e.g. SpecAugment masks in transformers)
        test, train_all = man[man.fold == fold], man[man.fold != fold]
        split = SPLIT
        if split == "cross":  # train: other session groups, scripted or a situation not in part k
            train_all = man[(man.sfold != fold) & ((man.cpart == -1) | (man.cpart != fold))]
            assert len(test) and len(train_all), f"fold {fold}: empty train or test (LIMIT too small?)"
        if split in ("speaker", "cross") and HOLDOUT == "none":
            is_val = pd.Series(False, index=train_all.index)
        elif split == "speaker":
            # THAI-SER: hold out whole sessions (two actors in one conversation), as its folds do
            grp = "session_id" if "session_id" in train_all else "speaker_id"
            spk = train_all[grp].unique()
            val_spk = set(rng.choice(spk, size=max(1, int(0.15 * len(spk))), replace=False))
            is_val = train_all[grp].isin(val_spk)
        else:
            is_val = train_all.index.isin(train_all.groupby("label").sample(frac=0.1, random_state=42).index)
        val, tr = train_all[is_val], train_all[~is_val]
        print(f"\n=== fold {fold}: train {len(tr)}  val {len(val)} ({val.speaker_id.nunique()} spk)  "
              f"test {len(test)}", flush=True)
        model, body, head = build()
        best = train(model, body, head, forward, data, tr, val, rng, device, epochs, batch, lr,
                     head_lr, tag=f"fold {fold}", keep=keep, loss_fn=loss_fn)
        if SCORE == "val":  # pilot: score the validation speakers, never the test fold
            test = val
        probs = predict(model, forward, data, test, device)
        pred = probs.argmax(axis=1)
        print(f"fold {fold} TEST UA {balanced_accuracy_score(test.label, pred):.3f}  "
              f"({keep} epoch, val UA {best:.3f})  {time.time() - t0:.0f}s", flush=True)
        out = test[["idx", "speaker_id", "emotion", "gender", "accent", "fold"]].copy()
        if SCORE == "val":  # "fold" = the run's fold (resume logic); the rows' own fold kept apart
            out["row_fold"], out["fold"] = out.fold, fold
        out["pred"] = [CLASSES[k] for k in pred]
        for k, c in enumerate(CLASSES):
            out[f"p_{c}"] = probs[:, k]
        out["best_val_UA"] = best
        out["cfg"] = cfg
        all_preds.append(out)
        if len(man) > 1000:  # not a LIMIT smoke test
            os.makedirs(os.path.dirname(out_csv), exist_ok=True)
            pd.concat(all_preds).to_csv(out_csv, index=False)
        if os.environ.get("SAVE_FOLDS"):  # per-fold weights for the frozen-encoder fusion runs
            save_trainable(model, os.path.join(os.environ["SAVE_FOLDS"],
                           os.path.basename(out_csv).replace("_preds.csv", f"_fold{fold}.pt")))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    res = pd.concat(all_preds)
    per_fold = res.groupby("fold").apply(lambda g: balanced_accuracy_score(g.emotion, g.pred),
                                         include_groups=False)
    print("\nTEST UA per fold:", per_fold.round(3).to_dict())
    print(f"UA {per_fold.mean():.3f} ± {per_fold.std(ddof=1) if len(per_fold) > 1 else 0:.3f}")


def train_final(build, forward, data, rng, device, epochs, batch, lr, head_lr, save_path):
    """Train on every speaker except APP_HOLDOUT for a fixed number of epochs and save the
    trainable weights (fp16) for the app."""
    tr = data.man[~data.man.speaker_id.isin(APP_HOLDOUT)]
    print(f"final model: {len(tr)} utterances, {tr.speaker_id.nunique()} speakers, {epochs} epochs",
          flush=True)
    model, body, head = build()
    train(model, body, head, forward, data, tr, tr.iloc[:0], rng, device, epochs, batch, lr,
          head_lr, tag="final")
    save_trainable(model, save_path)
    return model


def save_trainable(model, save_path):
    """Save the trainable weights only (fp16); the frozen ones come from the pretrained model."""
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    state = {k: v.half() for k, v in model.state_dict().items() if k in keep}
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save(state, save_path)
    print(f"saved {save_path}  ({sum(v.numel() for v in state.values()) / 1e6:.1f}M params)")
