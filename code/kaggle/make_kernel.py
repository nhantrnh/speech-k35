"""Build a Kaggle script kernel that runs a list of (env, script) jobs on ViSEC or THAI-SER.

The kernel embeds code/scripts and code/results/folds_visec.csv from the committed HEAD
(commit first), prepares the data itself (default: downloads ViSEC), runs the jobs in order and
leaves every *_preds.csv, every code/results/thaiser_* output (files and folders),
data_thaiser/manifest.csv (as thaiser_manifest.csv), plus any per-fold weights written to
SAVE_FOLDS=/kaggle/working/results, in the output.

usage: python code/kaggle/make_kernel.py <outdir> <kernel id user/slug> '<jobs json>' ['<options json>']
jobs json:    [{"script": "17_finetune_exhubert.py", "env": {"FOLDS": "0", ...}}, ...]
options json: {"sources": ["user/kernel", ...],   other kernels whose output is mounted under
                                                  /kaggle/input (same account if private)
               "extra": ["code/results/x_preds.csv", ...],   more committed files to embed
               "files": [...],   same as "extra" (THAI-SER: ["code/results/folds_thaiser.csv"])
               "prep": ["41_thaiser_prepare.py"],   data preparation scripts run before the jobs
                                 (default ["00_download_visec.py", "01_extract_wavs.py"])
               "pip": ["pkg", ...],   more packages to pip install (librosa, soundfile and
                                 praat-parselmouth always are)
              Every script gets CODE_COMMIT = the full id of ref (finetune_common.py stores it in
              the run config under SPLIT=cross).
              The kernel passes the Kaggle secret HF_TOKEN (if attached to the kernel) to every
              script as HF_TOKEN; it is skipped silently when absent and never printed.
               "ref": "HEAD",   commit or tree to embed (a tree from `git write-tree` lets a smoke
                                test run code that is not committed yet)
               "allow_dirty": false}   embed HEAD although code/ has uncommitted changes
              Every prep and job script must exist at ref (a new, uncommitted script is refused).
              Do not embed a *_preds.csv that a fine-tuning job writes: run_cv would resume from
              it and skip the folds already in it.
then:      KAGGLE_CONFIG_DIR=<creds dir> kaggle kernels push -p <outdir> --accelerator NvidiaTeslaT4
THAI-SER pipeline check (paper/PLAN_C.md step 2):
  jobs    [{"script": "42_thaiser_probe.py", "env": {}}]
  options {"prep": ["41_thaiser_prepare.py"], "files": ["code/results/folds_thaiser.csv"]}

Run one fold per kernel job for ExHuBERT: it does not release all GPU memory between folds.
"""
import base64
import json
import os
import subprocess
import sys

out, kid, jobs = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
opts = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ref = opts.get("ref", "HEAD")
embed = ["code/results/folds_visec.csv", *opts.get("extra", []), *opts.get("files", [])]
# a SPLIT=cross job reads folds_thaiser_cross.csv: fail here, not after the 4.5 GB data download
if any(j.get("env", {}).get("SPLIT") == "cross" for j in jobs):
    for need in ("code/results/folds_thaiser.csv", "code/results/folds_thaiser_cross.csv"):
        if need not in embed:
            sys.exit(f"SPLIT=cross jobs need {need} in options[\"files\"]")
prep = opts.get("prep", ["00_download_visec.py", "01_extract_wavs.py"])
# the kernel embeds the committed code: refuse when the working tree differs, or the kernel would
# silently run older code than the one just reviewed
dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--", "code/scripts", "code/kaggle", *embed],
                       capture_output=True, text=True, check=True).stdout.strip()
if dirty and ref == "HEAD" and not opts.get("allow_dirty"):
    sys.exit(f"uncommitted changes in code/ (commit them first):\n{dirty}")
# a script that is not at ref (e.g. new and uncommitted, with allow_dirty) would only fail on Kaggle
absent = [s for s in prep + [j["script"] for j in jobs]
          if subprocess.run(["git", "-C", repo, "cat-file", "-e", f"{ref}:code/scripts/{s}"],
                            capture_output=True).returncode]
if absent:
    sys.exit(f"not in {ref} (commit them first): {absent}")
tgz = subprocess.run(["git", "-C", repo, "archive", "--format=tar.gz", ref, "code/scripts", *embed],
                     capture_output=True, check=True).stdout
commit = subprocess.run(["git", "-C", repo, "rev-parse", "--short", ref], capture_output=True,
                        text=True, check=True).stdout.strip()
commit_full = subprocess.run(["git", "-C", repo, "rev-parse", ref], capture_output=True,
                             text=True, check=True).stdout.strip()
run = f'''"""Kaggle runner ({kid}) @ {commit}: {", ".join(prep)}, then {len(jobs)} job(s)."""
import base64, glob, io, json, os, shutil, subprocess, sys, tarfile

CODE_TGZ = "{base64.b64encode(tgz).decode()}"
JOBS = json.loads({json.dumps(json.dumps(jobs))})
PREP = json.loads({json.dumps(json.dumps(prep))})
PIP = json.loads({json.dumps(json.dumps(opts.get("pip", [])))})

work = "/kaggle/working/ck"
results = "/kaggle/working/results"
os.makedirs(work, exist_ok=True)
os.makedirs(results, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE_TGZ)), mode="r:gz").extractall(work)
os.chdir(work)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "librosa", "soundfile",
                "praat-parselmouth", *PIP], check=False)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
base_env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_DISABLE_XET="1",
                CODE_COMMIT="{commit_full}")  # the embedded commit (or tree); recorded in run configs
try:  # Kaggle secret HF_TOKEN, if the account has one attached: higher Hub rate limits (never printed)
    from kaggle_secrets import UserSecretsClient
    _tok = UserSecretsClient().get_secret("HF_TOKEN")
    if _tok:
        base_env["HF_TOKEN"] = _tok
except Exception:
    pass
print("HF_TOKEN:", "set from Kaggle secret" if base_env.get("HF_TOKEN") else "not set", flush=True)
for s in PREP:
    if subprocess.run([sys.executable, f"code/scripts/{{s}}"], env=base_env).returncode:
        shutil.rmtree(work)  # keep a partial dataset out of the output
        sys.exit(f"FAILED {{s}}")
failed = []
for j in JOBS:
    print(f"\\n######## {{j}}", flush=True)
    r = subprocess.run([sys.executable, f"code/scripts/{{j['script']}}"], env={{**base_env, **j["env"]}})
    print(f"######## rc={{r.returncode}}", flush=True)
    if r.returncode:
        failed.append(j)
    for f in glob.glob(f"{{work}}/code/results/*_preds.csv") + glob.glob(f"{{work}}/code/models/*.pt"):
        shutil.copy(f, results)
    for f in glob.glob(f"{{work}}/code/results/thaiser_*"):  # THAI-SER probe: npz, csv, listen/
        if os.path.isdir(f):
            shutil.copytree(f, os.path.join(results, os.path.basename(f)), dirs_exist_ok=True)
        else:
            shutil.copy(f, results)
    if os.path.exists(f"{{work}}/data_thaiser/manifest.csv"):  # durations, for later analyses
        shutil.copy(f"{{work}}/data_thaiser/manifest.csv", os.path.join(results, "thaiser_manifest.csv"))
shutil.rmtree(work)  # the dataset copy would otherwise fill the output
print(sorted(os.listdir(results)))
if failed:  # make Kaggle report an error instead of "complete"
    sys.exit(f"FAILED jobs: {{failed}}")
'''
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "run.py"), "w") as fh:
    fh.write(run)
with open(os.path.join(out, "kernel-metadata.json"), "w") as fh:
    json.dump({"id": kid, "title": kid.split("/")[1].replace("-", " "), "code_file": "run.py",
               "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
               "enable_internet": True, "dataset_sources": [], "competition_sources": [],
               "kernel_sources": opts.get("sources", [])}, fh)
print(out, kid, commit, f"{len(run) / 1e3:.0f} kB")
