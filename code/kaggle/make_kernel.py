"""Build a Kaggle script kernel that runs a list of (env, script) jobs on ViSEC.

The kernel embeds code/scripts and code/results/folds_visec.csv from the committed HEAD
(commit first), downloads ViSEC itself, runs the jobs in order and leaves every *_preds.csv,
plus any per-fold weights written to SAVE_FOLDS=/kaggle/working/results, in the output.

usage: python code/kaggle/make_kernel.py <outdir> <kernel id user/slug> '<jobs json>' ['<options json>']
jobs json:    [{"script": "17_finetune_exhubert.py", "env": {"FOLDS": "0", ...}}, ...]
options json: {"sources": ["user/kernel", ...],   other kernels whose output is mounted under
                                                  /kaggle/input (same account if private)
               "extra": ["code/results/x_preds.csv", ...],   more committed files to embed
               "ref": "HEAD"}   commit or tree to embed (a tree from `git write-tree` lets a smoke
                                test run code that is not committed yet)
              Do not embed a *_preds.csv that a fine-tuning job writes: run_cv would resume from
              it and skip the folds already in it.
then:      KAGGLE_CONFIG_DIR=<creds dir> kaggle kernels push -p <outdir> --accelerator NvidiaTeslaT4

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
# the kernel embeds the committed code: refuse when the working tree differs, or the kernel would
# silently run older code than the one just reviewed
dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--", "code/scripts", "code/kaggle"],
                       capture_output=True, text=True, check=True).stdout.strip()
if dirty and opts.get("ref", "HEAD") == "HEAD" and not opts.get("allow_dirty"):
    sys.exit(f"uncommitted changes in code/ (commit them first):\n{dirty}")
tgz = subprocess.run(["git", "-C", repo, "archive", "--format=tar.gz", opts.get("ref", "HEAD"), "code/scripts",
                      "code/results/folds_visec.csv", *opts.get("extra", [])], capture_output=True, check=True).stdout
commit = subprocess.run(["git", "-C", repo, "rev-parse", "--short", opts.get("ref", "HEAD")], capture_output=True,
                        text=True, check=True).stdout.strip()
run = f'''"""Kaggle runner ({kid}) @ {commit}: ViSEC download, then {len(jobs)} job(s)."""
import base64, glob, io, json, os, shutil, subprocess, sys, tarfile

CODE_TGZ = "{base64.b64encode(tgz).decode()}"
JOBS = json.loads({json.dumps(json.dumps(jobs))})

work = "/kaggle/working/ck"
results = "/kaggle/working/results"
os.makedirs(work, exist_ok=True)
os.makedirs(results, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE_TGZ)), mode="r:gz").extractall(work)
os.chdir(work)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "librosa", "soundfile",
                "praat-parselmouth"], check=False)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
base_env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_DISABLE_XET="1")
for s in ["00_download_visec.py", "01_extract_wavs.py"]:
    if subprocess.run([sys.executable, f"code/scripts/{{s}}"], env=base_env).returncode:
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
