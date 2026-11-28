"""THAI-SER pipeline check, step 2 of paper/PLAN_C.md (criteria fixed before any THAI-SER number).

Frozen embeddings, mean-pooled over the real frames only: each utterance runs alone, unpadded
(batch of one), so neither the pool nor wav2vec2-base's group-norm feature encoder sees padding.
  w2v2_en   facebook/wav2vec2-base, last transformer layer (last_hidden_state), 768-d
  exhubert  amiriparian/ExHuBERT (loaded as exhubert_common.py), the 256-d input of its
            classifier: projector(last_hidden_state) averaged over frames, i.e. the vector its
            own forward pools (ExHuBERT_model.py, no weighted layer sum in the config) and that
            B1 (POOL=masked_mean) pools during fine-tuning
  w2v2_th   airesearch/wav2vec2-large-xlsr-53-th (XLSR-53 fine-tuned for Thai ASR), last
            transformer layer, 1024-d; reference only, not a criterion (THAI=0 skips it)
  w2v2_th_avg  the same model and the same forward pass (output_hidden_states=True): the mean of
            the 24 transformer layer outputs (hidden_states[1:25]; hidden_states[0], the
            CNN/feature-projection output entering the transformer, is left out), then the mean
            over frames, 1024-d. In this stable-layer-norm encoder hidden_states[1..23] are the
            raw layer outputs and hidden_states[24] is the last layer after the final layer norm
            (= last_hidden_state). Reason: the last layer was fine-tuned for ASR and may carry
            little paralinguistic information, and picking a layer after seeing the probe numbers
            would be optimistic, so both variants are fixed now, before any THAI-SER number.
            Reference only, not a criterion; THAI=0 skips it too. Not computed for ExHuBERT or
            wav2vec2-base.
Each model's own feature extractor is used (all three normalise the waveform; ExHuBERT uses the
hubert-base-ls960 one, as every other script here).

Probe: StandardScaler + LogisticRegression(class_weight="balanced", C=1, lbfgs), on the paper's
8 session folds (folds_thaiser.csv paper_fold / paper_role): for fold k, train on every
utterance with paper_fold != k (val and test studios of the other blocks), test on paper_fold == k
and paper_role == "test". The "val" studios of block k are in neither set (the paper tunes on
them; a fixed probe needs no tuning). Unweighted accuracy (balanced accuracy) per fold, mean ± SD
(ddof 1). Control: same probe with the training labels permuted, 10 permutations per fold
(all from np.random.default_rng(0), drawn in fold order); a fold's shuffled UA is the mean over its
10 permutations (their SD is stored as UA_perm_sd), and the criterion uses the mean of these 8
fold values. Averaging 10 permutations keeps one unlucky permutation from deciding the check.
Criteria (PLAN_C step 2), on the 8-fold mean, for w2v2_en and exhubert:
  UA >= 0.50                         PASS / FAIL
  shuffled-label UA in 0.25 ± 0.03   PASS / FAIL
A full run (no LIMIT, no FAKE) asserts that every model has all 8 folds in both conditions.
Listening check: 10 random utterances per class (rng seed 0) copied to
code/results/thaiser_listen/NN_<audio stem>.wav in shuffled order (the name carries no label),
with thaiser_listen/key.csv (file, audio_id, emotion, assigned_emo, agreement, speaker, duration).

Reads   data_thaiser/manifest.csv + wavs (script 41), code/results/folds_thaiser.csv
Writes  code/results/thaiser_emb_<model>.npz   idx, emb (float32), model, revision, layer
        code/results/thaiser_probe_folds.csv   model, condition (true|shuffled), fold, n_train, n_test, UA,
                                               UA_perm_sd, n_perm, converged
        code/results/thaiser_probe_summary.csv model, condition, mean, sd, criterion, result
        code/results/thaiser_listen/
        (LIMIT or FAKE add "_test" / "_fake" to every name, so a smoke test never overwrites a run)
Env     THAI=0          skip w2v2_th and w2v2_th_avg
        PROBE_ONLY=1    reuse the npz files, no model loading
        FAKE=1          no models, no audio: random embeddings (pure noise, and noise + a class
                        shift) on the real fold structure, to test the probe on a machine
                        without transformers; no listening export
        LIMIT=N         first N utterances (smoke test of the extraction)
        THAISER_DIR, RESULTS_DIR  override the data and output directories
        N_JOBS          parallel probe fits (default -1: all cores)
Run     Kaggle T4 after 41_thaiser_prepare.py (make_kernel.py "prep"): about 35 min for the three
        models (ExHuBERT ~15, wav2vec2-base ~5, XLSR-53 large ~15), outputs about 105 MB.
"""
import os
import shutil
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("THAISER_DIR", os.path.join(os.path.dirname(CODE_DIR), "data_thaiser"))
RESULTS = os.environ.get("RESULTS_DIR", os.path.join(CODE_DIR, "results"))
FOLDS_CSV = os.path.join(CODE_DIR, "results", "folds_thaiser.csv")
SR = 16000
CLASSES = ["angry", "happy", "neutral", "sad"]
LIMIT = int(os.environ.get("LIMIT", 0))
FAKE = os.environ.get("FAKE") == "1"
PROBE_ONLY = os.environ.get("PROBE_ONLY") == "1"
SUFFIX = "_fake" if FAKE else ("_test" if LIMIT else "")
# name -> (repo, revision, layer description); revisions are the hub commits of 29/11/2026
MODELS = {
    "w2v2_en": ("facebook/wav2vec2-base", "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8",
                "last_hidden_state (layer 12 of 12), mean over frames"),
    "exhubert": ("amiriparian/ExHuBERT", None,  # revision pinned in exhubert_common.REVISION
                 "projector(last_hidden_state), mean over frames = classifier input (256-d)"),
    "w2v2_th": ("airesearch/wav2vec2-large-xlsr-53-th", "3155938c549b23eee16b1d4b55dcb161b7fe4bcf",
                "last_hidden_state (layer 24 of 24), mean over frames"),
    "w2v2_th_avg": ("airesearch/wav2vec2-large-xlsr-53-th", "3155938c549b23eee16b1d4b55dcb161b7fe4bcf",
                    "mean of hidden_states[1:25] (the 24 transformer layers, not the CNN output), "
                    "then mean over frames"),
}
# extra embeddings taken from the same forward pass as their parent model (not run separately)
DERIVED = {"w2v2_th_avg": "w2v2_th"}
THAI_MODELS = ("w2v2_th", "w2v2_th_avg")
CRITERION_MODELS = ("w2v2_en", "exhubert")
UA_MIN, SHUF_MID, SHUF_TOL = 0.50, 0.25, 0.03
N_FOLDS = 8
N_PERM = 10  # label permutations per fold for the shuffled-label control
N_JOBS = int(os.environ.get("N_JOBS", -1))  # parallel probe fits (joblib)


# ---------------------------------------------------------------- probe (pure, no torch)
def fit_ua(X_tr, y_tr, X_te, y_te):
    """(UA, converged) of one scaled, class-balanced logistic regression."""
    clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", C=1.0, max_iter=5000))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X_tr, y_tr)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return balanced_accuracy_score(y_te, clf.predict(X_te)), converged


def probe(X, y, paper_fold, paper_role, n_perm=N_PERM, seed=0):
    """True-label and shuffled-label UA per paper fold.

    X (n, d), y (n,) labels, paper_fold (n,) ints 0..7, paper_role (n,) "val"|"test".
    Shuffled: n_perm permutations of the training labels per fold, all drawn from one
    np.random.default_rng(seed) in fold order; the fold's value is their mean UA.
    Returns a DataFrame: condition, fold, n_train, n_test, UA, UA_perm_sd, n_perm, converged."""
    rng, true_rows, shuf_rows = np.random.default_rng(seed), [], []
    for k in range(N_FOLDS):
        tr = paper_fold != k
        te = (paper_fold == k) & (paper_role == "test")
        if not te.any() or len(np.unique(y[tr])) < 2:  # only in a LIMIT smoke test
            continue
        labels = [y[tr]] + [rng.permutation(y[tr]) for _ in range(n_perm)]
        res = Parallel(n_jobs=N_JOBS)(delayed(fit_ua)(X[tr], yy, X[te], y[te]) for yy in labels)
        ua = np.array([r[0] for r in res])
        conv = [r[1] for r in res]
        if not all(conv):
            print(f"  WARNING: fold {k}: {conv.count(False)} logistic regression(s) did not converge", flush=True)
        base = {"fold": k, "n_train": int(tr.sum()), "n_test": int(te.sum())}
        true_rows.append({"condition": "true", **base, "UA": ua[0], "UA_perm_sd": np.nan, "n_perm": 0,
                          "converged": conv[0]})
        shuf_rows.append({"condition": "shuffled", **base, "UA": ua[1:].mean(),
                          "UA_perm_sd": ua[1:].std(ddof=1) if n_perm > 1 else 0.0, "n_perm": n_perm,
                          "converged": all(conv[1:])})
    return pd.DataFrame(true_rows + shuf_rows)


def probe_model(name, X, folds):
    """True-label and shuffled-label probe of one embedding matrix aligned with folds (by idx)."""
    r = probe(X, folds.emotion.values, folds.paper_fold.values, folds.paper_role.values)
    r.insert(0, "model", name)
    return r


def summarise(per_fold):
    rows = []
    for (name, cond), g in per_fold.groupby(["model", "condition"], sort=False):
        mean, sd = g.UA.mean(), g.UA.std(ddof=1) if len(g) > 1 else 0.0
        if name not in CRITERION_MODELS:
            crit, result = "reference only", "-"
        elif cond == "true":
            crit, result = f"UA >= {UA_MIN}", "PASS" if mean >= UA_MIN else "FAIL"
        else:
            crit = f"UA in {SHUF_MID} ± {SHUF_TOL}"
            result = "PASS" if abs(mean - SHUF_MID) <= SHUF_TOL else "FAIL"
        rows.append({"model": name, "condition": cond, "n_folds": len(g), "mean": mean, "sd": sd,
                     "criterion": crit, "result": result})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- data checks
def load_aligned(limit):
    """Manifest and folds, checked to agree on every shared column (as finetune_common.Data)."""
    folds = pd.read_csv(FOLDS_CSV)
    man = pd.read_csv(os.path.join(DATA_DIR, "manifest.csv"))
    if limit:
        folds = folds.head(limit)
    assert len(man) == len(folds), f"manifest {len(man)} rows, folds {len(folds)}"
    for col in ("idx", "audio_id", "speaker_id", "session_id", "emotion"):
        assert (man[col].values == folds[col].values).all(), f"manifest and folds differ on {col}"
    return man, folds


def fake_embeddings(folds):
    """Two fake 256-d sets on the real labels: pure noise (expect UA ~0.25) and noise plus a
    per-class mean shift (expect UA well above 0.5); both should give ~0.25 with shuffled labels."""
    rng = np.random.default_rng(1)
    n, d = len(folds), 256
    lab = folds.emotion.map(CLASSES.index).values
    shift = rng.normal(size=(len(CLASSES), d))
    noise = rng.normal(size=(n, d)).astype(np.float32)
    return {"fake_noise": noise, "fake_signal": (noise + 0.3 * shift[lab]).astype(np.float32)}


# ---------------------------------------------------------------- extraction (GPU, transformers)
def extract(name, man, device):
    """Embeddings of model `name` and of its DERIVED variants, from one forward pass per utterance.
    Returns ({name: X}, revision)."""
    import librosa
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

    repo, rev, _ = MODELS[name]
    if name == "exhubert":
        from exhubert_common import REVISION, load_exhubert
        fe, model = load_exhubert(device)
        rev = REVISION

        def embed(x):
            h = model.hubert(x, return_dict=True).last_hidden_state
            return {name: model.projector(h)[0].mean(dim=0)}
    elif name == "w2v2_th":
        fe = Wav2Vec2FeatureExtractor.from_pretrained(repo, revision=rev)
        model = Wav2Vec2Model.from_pretrained(repo, revision=rev).to(device).eval()

        def embed(x):
            o = model(x, output_hidden_states=True, return_dict=True)
            hs = o.hidden_states
            assert len(hs) == model.config.num_hidden_layers + 1, len(hs)
            return {"w2v2_th": o.last_hidden_state[0].mean(dim=0),
                    "w2v2_th_avg": torch.stack(hs[1:]).mean(dim=0)[0].mean(dim=0)}
    else:
        fe = Wav2Vec2FeatureExtractor.from_pretrained(repo, revision=rev)
        model = Wav2Vec2Model.from_pretrained(repo, revision=rev).to(device).eval()

        def embed(x):
            return {name: model(x, return_dict=True).last_hidden_state[0].mean(dim=0)}
    print(f"{name}: {repo}@{rev}  normalize={getattr(fe, 'do_normalize', None)}  "
          f"params {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M", flush=True)
    model.eval()
    out, t0 = {}, time.time()
    with torch.no_grad():
        for i, path in enumerate(man.wav_path):
            w, _ = librosa.load(os.path.join(DATA_DIR, path), sr=SR)
            x = np.asarray(fe(w, sampling_rate=SR)["input_values"][0], dtype=np.float32)
            for k, v in embed(torch.from_numpy(x).reshape(1, -1).to(device)).items():
                out.setdefault(k, []).append(v.float().cpu().numpy())
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(man)}  {time.time() - t0:.0f}s", flush=True)
    out = {k: np.stack(v) for k, v in out.items()}
    assert set(out) == {name} | {d for d, p in DERIVED.items() if p == name}, sorted(out)
    for k, X in out.items():
        assert np.isfinite(X).all(), f"{k}: non-finite embeddings"
        print(f"  {k}: {X.shape}", flush=True)
    print(f"  {name}: {(time.time() - t0) / len(man):.3f} s/utt", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out, rev


def export_listen(man, folds, n_per_class=10):
    rng = np.random.default_rng(0)
    out_dir = os.path.join(RESULTS, f"thaiser_listen{SUFFIX}")
    os.makedirs(out_dir, exist_ok=True)
    pick = []
    for c in CLASSES:
        pos = np.flatnonzero(folds.emotion.values == c)
        pick.extend(rng.choice(pos, size=min(n_per_class, len(pos)), replace=False))
    pick = rng.permutation(pick)
    rows = []
    for k, i in enumerate(pick):
        m, f = man.iloc[i], folds.iloc[i]
        name = f"{k + 1:02d}_{os.path.basename(m.wav_path)}"
        shutil.copy(os.path.join(DATA_DIR, m.wav_path), os.path.join(out_dir, name))
        rows.append({"file": name, "audio_id": m.audio_id, "emotion": f.emotion, "assigned_emo": f.assigned_emo,
                     "agreement": f.agreement, "speaker_id": f.speaker_id, "duration": m.duration})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "key.csv"), index=False)
    print(f"listening set: {len(rows)} clips in {out_dir}")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    names = [n for n in MODELS if n not in THAI_MODELS or os.environ.get("THAI", "1") != "0"]
    if FAKE:
        folds = pd.read_csv(FOLDS_CSV)
        embs = fake_embeddings(folds)
    else:
        man, folds = load_aligned(LIMIT)
        embs = {}
        if PROBE_ONLY:
            for n in names:
                z = np.load(os.path.join(RESULTS, f"thaiser_emb_{n}{SUFFIX}.npz"))
                assert (z["idx"] == folds.idx.values).all(), f"{n}: npz idx differs from folds"
                embs[n] = z["emb"]
        else:
            import torch
            import transformers
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"torch {torch.__version__}  transformers {transformers.__version__}  device {device}  "
                  f"utterances {len(man)}", flush=True)
            for n in names:
                if n in DERIVED:  # comes out of its parent's forward pass
                    continue
                out, rev = extract(n, man, device)
                for k, X in out.items():
                    np.savez(os.path.join(RESULTS, f"thaiser_emb_{k}{SUFFIX}.npz"), idx=man.idx.values, emb=X,
                             model=MODELS[k][0], revision=rev, layer=MODELS[k][2])
                    embs[k] = X
            export_listen(man, folds)
    per_fold = pd.concat([probe_model(n, X, folds) for n, X in embs.items()], ignore_index=True)
    if per_fold.empty:  # LIMIT smoke test: no paper fold has both classes in train and a test studio
        print("no paper fold to probe in this subset (LIMIT); extraction and export only")
        return
    if not (LIMIT or FAKE):
        n = per_fold.groupby(["model", "condition"]).fold.nunique()
        assert (n == N_FOLDS).all() and len(n) == 2 * len(embs), f"missing folds:\n{n}"
    summary = summarise(per_fold)
    per_fold.to_csv(os.path.join(RESULTS, f"thaiser_probe_folds{SUFFIX}.csv"), index=False)
    summary.to_csv(os.path.join(RESULTS, f"thaiser_probe_summary{SUFFIX}.csv"), index=False)
    print("\nUA per paper fold:")
    print(per_fold.pivot_table(index=["model", "condition"], columns="fold", values="UA", sort=False).round(3))
    print()
    for r in summary.itertuples():
        print(f"{r.model:12s} {r.condition:9s} UA {r.mean:.3f} ± {r.sd:.3f} ({r.n_folds} folds)  "
              f"{r.criterion:20s} {r.result}")
    crit = summary[summary.model.isin(CRITERION_MODELS)]
    if len(crit):
        print("\nOVERALL:", "PASS" if (crit.result == "PASS").all() else "FAIL",
              "(criteria of paper/PLAN_C.md step 2; w2v2_th, w2v2_th_avg are reference only)")


if __name__ == "__main__":
    main()
