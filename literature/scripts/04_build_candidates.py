"""Build the screened candidate list of speech emotion recognition papers (2021–2026).

Inputs (collected with OpenAlex and the ISCA Archive indexes):
  argv[1] openalex rows json, argv[2] interspeech (ISCA) json
Output: candidates.csv next to this script + printed summary tables.
"""
import json, re, sys, os, collections, warnings
warnings.filterwarnings('ignore', 'This pattern is interpreted as a regular expression')
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANK = {  # conferences: CORE2023 (verified on portal.core.edu.au); journals: quartile NOT yet verified on Scimago
    "Interspeech": "A (CORE2023)", "ACL": "A* (CORE2023)", "EMNLP": "A* (CORE2023)", "NAACL": "A (CORE2023)",
    "AAAI": "A* (CORE2023)", "IJCAI": "A* (CORE2023)", "ACM MM": "A* (CORE2023)", "NeurIPS": "A* (CORE2023)",
    "ICLR": "A* (CORE2023)", "ICML": "A* (CORE2023)", "ICASSP": "B (CORE2023)",
}
EXCLUDED_VENUES = {"ICASSP"}  # below the rubric's A/A* bar
CAUTION_VENUES = {"IEEE Access", "EURASIP JASMP"}

oa = json.load(open(sys.argv[1]))
isca = json.load(open(sys.argv[2]))
df = pd.DataFrame(oa)
# Interspeech 2026 is only in the ISCA index (not yet in OpenAlex): add titles without abstract/citations
is26 = pd.DataFrame([dict(venue="Interspeech", year=p["year"], title=p["title"], cited=None, doi=None, openalex=p["url"], abstract="")
                     for p in isca if p["year"] == 2026])
df = pd.concat([df, is26], ignore_index=True)
df["title_norm"] = df.title.str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.strip()
df = df.sort_values("cited", ascending=False, na_position="last").drop_duplicates("title_norm")

text = (df.title.fillna("") + " " + df.abstract.fillna("")).str.lower()
title = df.title.fillna("").str.lower()
GENERATION = r"synthes|text-to-speech|\btts\b|voice conversion|emotion conversion|speech generation|generating emotional|talking (head|face)|singing"
RECOG = r"recogni|classif|detect|estimat|predict|represent|benchmark|corpus|dataset|database|analys|understand|perception of|reasoning|captioning"
is_generation = title.str.contains(GENERATION) & ~title.str.contains(r"recogni|classif")
is_recog = title.str.contains(RECOG) | text.str.contains(r"speech emotion recognition|emotion recognition")
df["keep"] = (~df.venue.isin(EXCLUDED_VENUES)) & is_recog & ~is_generation
df["rank"] = df.venue.map(RANK).fillna("journal: Q1/Q2 expected, verify on Scimago")
df.loc[df.venue.isin(CAUTION_VENUES), "rank"] = "journal: verify on Scimago (caution venue)"

DIRS = {
    "SSL / foundation model": r"self-supervised|wav2vec|hubert|wavlm|data2vec|whisper|emotion2vec|foundation model|pre-?trained (speech|model)",
    "Audio/Speech LLM": r"large language model|\bllm|audio language model|speech language model|qwen|salmonn|gpt-4|chain-of-thought|reasoning",
    "Multimodal (text/visual + audio)": r"multimodal|multi-modal|text and (speech|audio)|acoustic and (lexical|linguistic|textual)|transcript|asr|visual|facial",
    "Cross-corpus / domain adaptation": r"cross-corpus|cross corpus|domain adaptation|domain generali|unsupervised domain|source-free|transfer learning",
    "Cross-lingual / multilingual / low-resource": r"cross-lingual|crosslingual|multilingual|multi-lingual|low-resource|low resource|language-independent|non-english",
    "Label ambiguity / soft labels / annotator": r"ambigu|soft label|annotator|uncertaint|disagree|label noise|subjectiv|distribution label|inter-rater",
    "Dimensional (arousal/valence)": r"arousal|valence|dominance|dimensional|continuous emotion",
    "Robustness (noise/adversarial)": r"noise|noisy|adversarial|in-the-wild|in the wild|naturalistic|real-world|robustness",
    "Data augmentation / synthetic data": r"augment|synthetic data|generated data|mixup",
    "Fairness / bias / privacy": r"fairness|\bbias|gender|privacy|demographic|ethic",
    "Prosody / pitch / acoustic features": r"prosod|pitch|\bf0\b|intonation|fundamental frequency|voice quality|spectrogram feature|mfcc",
    "Efficiency / real-time / edge": r"real-time|realtime|lightweight|efficient|edge device|on-device|compress|distillation|pruning|quantiz",
    "Explainability / interpretability": r"explainab|interpretab|explanation|saliency|probing",
    "Speaker / personalization": r"speaker-aware|speaker normali|personaliz|speaker adaptation|speaker-independent|speaker information",
    "Conversation / context (ERC)": r"conversation|dialog|context-aware|contextual|utterance context",
    "Dataset / benchmark / challenge": r"new (dataset|corpus|database)|we (introduce|present|release|collect) (a |an )?(new )?(large-scale )?[a-z -]*(dataset|corpus|database|benchmark)|benchmark|challenge|toolkit",
}
for name, pat in DIRS.items():
    df[name] = text.str.contains(pat)

k = df[df.keep].copy()
cols = ["venue", "rank", "year", "cited", "title", "doi", "openalex"] + list(DIRS)
k.sort_values(["cited"], ascending=False)[cols + ["abstract"]].to_csv(os.path.join(HERE, "candidates.csv"), index=False)

print(f"collected {len(df)} unique | kept {len(k)} SER papers in A/A*/Q1/Q2 venues (dropped ICASSP, generation-only, non-recognition)")
print("\nkept per venue:\n", k.venue.value_counts().to_string())
trend = pd.DataFrame({d: k[k[d]].groupby("year").size() for d in DIRS}).T.fillna(0).astype(int)
trend["total"] = trend.sum(axis=1)
years = sorted(k.year.unique())
share = pd.DataFrame({d: (k[k[d]].groupby("year").size() / k.groupby("year").size() * 100) for d in DIRS}).T.fillna(0).round(0).astype(int)
print("\nNumber of kept papers per year:", k.groupby("year").size().to_dict())
print("\n% of each year's SER papers touching each direction (a paper can have several):")
print(share[years].sort_values(years[-2], ascending=False).to_string())
trend.to_csv(os.path.join(HERE, "direction_counts_by_year.csv"))
