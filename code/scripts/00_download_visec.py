"""Download ViSEC (CC-BY-4.0) from the Hugging Face mirror into data/visec/.

The original repo (hustep-lab/ViSEC) and its Google Drive link are no longer
reachable; Vinh727/HusTep_ViSEC is a second mirror with the same file.
"""
import os

from huggingface_hub import hf_hub_download

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data")
REPO_ID = "Dennis290/ViSEC"
FILENAME = "data/train-00000-of-00001.parquet"

path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=FILENAME, local_dir=os.path.join(DATA_DIR, "_hf"))
target = os.path.join(DATA_DIR, "visec", os.path.basename(FILENAME))
os.makedirs(os.path.dirname(target), exist_ok=True)
os.replace(path, target)
print("Saved", target, f"({os.path.getsize(target) / 1e6:.0f} MB)")
