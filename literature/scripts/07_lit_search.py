"""Multi-source literature search for SER methods (ported from the thesis repo's tools/lit_search.py).

Steps 01-06 only used OpenAlex + the ISCA index, filtered by venue. This script widens the net:
  1. keyword search in four indexes: OpenAlex, Semantic Scholar, Crossref (closed IEEE/ACM/Springer/Elsevier), arXiv;
  2. snowballing from seed papers (literature/lit_seeds.json): papers citing a seed and papers a seed cites,
     from both OpenAlex and Semantic Scholar (their citation graphs differ);
  3. merges duplicates, marks papers the docs already mention (DOI, arXiv id or title anywhere under literature/),
     scores the rest by topic words (speech + emotion required, method words as bonus), attaches the venue rank
     from venue_ranks.csv, and writes everything relevant for a human to read.

Output: literature/raw/lit_search_<date>.{json,md}. Known papers are kept (column "known") because the
reading list itself is being re-selected.
Usage: python3 literature/scripts/07_lit_search.py [--min-score 3] [--since 2021]
Only public metadata APIs, no keys, no personal data sent.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

LIT = Path(__file__).resolve().parents[1]
SEEDS = LIT / "lit_seeds.json"
OUT = LIT / "raw"
TOPIC = {  # a candidate needs both an "emotion" word and a "speech" word to score
    "emotion": ("emotion", "affective", "arousal", "valence", "paralinguistic"),
    "speech": ("speech", "spoken", "vocal", "voice", "acoustic", "audio", "prosod", "utterance"),
    "method": ("propose", "novel", "framework", "architecture", "contrastive", "distill", "self-supervised", "pretrain",
               "pre-train", "fine-tun", "adapter", "attention", "fusion", "pitch", "prosod", "tonal", "cross-lingual",
               "multilingual", "low-resource", "domain adaptation", "disentangl", "outperform", "state-of-the-art"),
}
OFF_TOPIC = ("music", "eeg", "facial expression", "text-to-speech", "speech synthesis", "voice conversion", "depression")
RANKS = {r["venue"].lower(): r["rank"] for r in csv.DictReader(open(LIT / "venue_ranks.csv", encoding="utf-8"))}
RANK_ALIASES = {  # substrings of index venue names -> venue_ranks.csv key
    "interspeech": "interspeech", "transactions on affective computing": "ieee trans. affective computing",
    "audio, speech, and language processing": "ieee/acm taslp", "audio, speech and language processing": "ieee/acm taslp",
    "aaai": "aaai", "neural information processing": "neurips", "neurips": "neurips", "learning representations": "iclr",
    "iclr": "iclr", "machine learning": "icml", "multimedia": "acm mm", "acoustics, speech": "icassp", "icassp": "icassp",
    "speech communication": "speech communication", "computer speech": "computer speech & language",
    "signal processing letters": "ieee signal processing letters", "expert systems with applications":
    "expert systems with applications", "knowledge-based systems": "knowledge-based systems",
    "pattern recognition": "pattern recognition", "information fusion": "information fusion",
    "transactions on multimedia": "ieee trans. multimedia", "information sciences": "information sciences",
    "applied soft computing": "applied soft computing", "engineering applications of artificial": "eng. appl. of ai",
    "selected topics in signal": "ieee journal of selected topics in signal processing",
    "pattern analysis and machine": "ieee transactions on pattern analysis and machine intelligence",
    "neurocomputing": "neurocomputing", "neural networks": "neural networks", "applied acoustics": "applied acoustics",
    "ieee access": "ieee access", "association for computational linguistics": "acl", "empirical methods": "emnlp",
}


def venue_rank(venue: str) -> str:
    v = (venue or "").lower()
    if v in RANKS:
        return RANKS[v]
    for sub, key in RANK_ALIASES.items():
        if sub in v:
            return RANKS.get(key, "")
    return ""


def get(url: str, tries: int = 4, pause: float = 1.1):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ser-course-lit-search/1.0"})
            with urllib.request.urlopen(req, timeout=40) as r:
                body = r.read().decode("utf-8")
            time.sleep(pause)
            return body
        except Exception as e:  # 429 / transient network errors: back off and retry
            if k == tries - 1:
                print(f"  ! {url[:100]} -> {e}")
                return None
            time.sleep(5 * (k + 1))


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def rec(title, year, venue, doi=None, arxiv=None, abstract="", source="", cited=None):
    doi = (doi or "").lower().removeprefix("https://doi.org/") or None
    return {"title": title or "", "year": year, "venue": venue or "", "doi": doi, "arxiv": arxiv,
            "abstract": abstract or "", "cited": cited, "found_by": {source}}


# ---------- OpenAlex ----------
def oa_abstract(inv):
    if not inv:
        return ""
    pos = {p: w for w, ps in inv.items() for p in ps}
    return " ".join(pos[i] for i in sorted(pos))


def oa_rec(w, source):
    ids = w.get("ids") or {}
    arx = None
    for loc in w.get("locations") or []:
        u = (loc.get("landing_page_url") or "")
        if "arxiv.org/abs/" in u:
            arx = u.split("arxiv.org/abs/")[1].split("v")[0]
    return rec(w.get("title"), w.get("publication_year"),
               ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
               ids.get("doi"), arx, oa_abstract(w.get("abstract_inverted_index")), source, w.get("cited_by_count"))


def oa_search(q, since):
    url = ("https://api.openalex.org/works?per-page=50&search=" + urllib.parse.quote(q)
           + f"&filter=from_publication_date:{since}-01-01")
    body = get(url, pause=0.2)
    return [oa_rec(w, f"openalex:q:{q}") for w in (json.loads(body)["results"] if body else [])]


def oa_work(seed):
    key = f"doi:{seed['doi']}" if seed.get("doi") else f"doi:10.48550/arXiv.{seed['arxiv']}"
    body = get("https://api.openalex.org/works/" + key, pause=0.2)
    return json.loads(body) if body else None


def oa_snowball(seed):
    w = oa_work(seed)
    if not w:
        return []
    wid = w["id"].rsplit("/", 1)[1]
    out = []
    body = get(f"https://api.openalex.org/works?per-page=200&filter=cites:{wid}", pause=0.2)
    out += [oa_rec(x, f"openalex:cites:{seed['name']}") for x in (json.loads(body)["results"] if body else [])]
    refs = [r.rsplit("/", 1)[1] for r in w.get("referenced_works") or []]
    for i in range(0, len(refs), 50):
        body = get("https://api.openalex.org/works?per-page=50&filter=openalex:" + "|".join(refs[i:i + 50]), pause=0.2)
        out += [oa_rec(x, f"openalex:ref:{seed['name']}") for x in (json.loads(body)["results"] if body else [])]
    return out


# ---------- Semantic Scholar ----------
S2 = "https://api.semanticscholar.org/graph/v1"
S2F = "title,year,venue,externalIds,abstract,citationCount"


def s2_rec(p, source):
    ex = p.get("externalIds") or {}
    return rec(p.get("title"), p.get("year"), p.get("venue"), ex.get("DOI"), ex.get("ArXiv"), p.get("abstract"), source,
               p.get("citationCount"))


def s2_search(q, since):
    body = get(f"{S2}/paper/search?limit=50&fields={S2F}&year={since}-&query=" + urllib.parse.quote(q))
    return [s2_rec(p, f"s2:q:{q}") for p in (json.loads(body).get("data") or [] if body else [])]


def s2_snowball(seed):
    pid = f"DOI:{seed['doi']}" if seed.get("doi") else f"arXiv:{seed['arxiv']}"
    out = []
    for edge, key in (("citations", "citingPaper"), ("references", "citedPaper")):
        body = get(f"{S2}/paper/{pid}/{edge}?limit=500&fields={S2F}")
        for c in (json.loads(body).get("data") or [] if body else []):
            if c.get(key):
                out.append(s2_rec(c[key], f"s2:{edge}:{seed['name']}"))
    return out


# ---------- Crossref (closed venues) ----------
def cr_search(q, since):
    url = ("https://api.crossref.org/works?rows=50&select=DOI,title,container-title,issued,abstract,is-referenced-by-count"
           f"&filter=from-pub-date:{since}&query.bibliographic=" + urllib.parse.quote(q))
    body = get(url, pause=0.5)
    out = []
    for it in (json.loads(body)["message"]["items"] if body else []):
        yr = ((it.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        out.append(rec((it.get("title") or [""])[0], yr, (it.get("container-title") or [""])[0], it.get("DOI"), None,
                       re.sub(r"<[^>]+>", " ", it.get("abstract") or ""), f"crossref:q:{q}",
                       it.get("is-referenced-by-count")))
    return out


# ---------- arXiv ----------
def ax_search(q, since):
    body = get("http://export.arxiv.org/api/query?max_results=50&search_query=all:" + urllib.parse.quote(f'"{q}"'),
               pause=3.0)
    if not body:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(body).findall("a:entry", ns):
        yr = int(e.findtext("a:published", "", ns)[:4] or 0)
        if yr >= since:
            aid = e.findtext("a:id", "", ns).rsplit("/abs/", 1)[-1].split("v")[0]
            out.append(rec(" ".join(e.findtext("a:title", "", ns).split()), yr, "arXiv", None, aid,
                           e.findtext("a:summary", "", ns), f"arxiv:q:{q}"))
    return out


# ---------- merge, filter, score ----------
def known_index():
    text = "\n".join(p.read_text(encoding="utf-8", errors="ignore").lower()
                     for p in LIT.rglob("*") if p.suffix == ".md" and "raw" not in p.parts)
    return text, norm_title(text)


def is_known(r, text, ntext):
    if r["doi"] and r["doi"] in text:
        return True
    if r["arxiv"] and r["arxiv"] in text:
        return True
    nt = norm_title(r["title"])
    return len(nt) > 25 and nt in ntext


def score(r):
    s = f"{r['title']} {r['abstract']}".lower()
    has = {k: sum(w in s for w in ws) for k, ws in TOPIC.items()}
    if not has["emotion"] or not has["speech"] or any(w in r["title"].lower() for w in OFF_TOPIC):
        return 0
    return (has["emotion"] + has["speech"] + has["method"]
            + 2 * any(w in r["title"].lower() for w in TOPIC["emotion"]))


def merge(recs):
    by = {}
    for r in recs:
        if not r["title"]:
            continue
        k = r["doi"] or (f"arxiv:{r['arxiv']}" if r["arxiv"] else norm_title(r["title"]))
        alt = norm_title(r["title"])
        hit = by.get(k) or by.get(alt)
        if hit:
            hit["found_by"] |= r["found_by"]
            for f in ("doi", "arxiv", "abstract", "year"):
                hit[f] = hit[f] or r[f]
            if (not hit["venue"] or hit["venue"] == "arXiv") and r["venue"]:
                hit["venue"] = r["venue"]  # prefer the published venue over the preprint
            hit["cited"] = max(hit["cited"] or 0, r["cited"] or 0)
        else:
            by[k] = by[alt] = r
    uniq = {id(v): v for v in by.values()}
    return list(uniq.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-score", type=int, default=3)
    ap.add_argument("--since", type=int, default=2021)
    a = ap.parse_args()
    cfg = json.loads(SEEDS.read_text(encoding="utf-8"))
    recs = []
    for q in cfg["queries"]:
        print("query:", q, flush=True)
        for fn in (oa_search, s2_search, cr_search, ax_search):
            recs += fn(q, a.since)
    for seed in cfg["seeds"]:
        print("snowball:", seed["name"], flush=True)
        recs += oa_snowball(seed) + s2_snowball(seed)
    allr = [r for r in merge(recs) if (r["year"] or 0) >= a.since]
    text, ntext = known_index()
    for r in allr:
        r["score"], r["known"], r["rank"] = score(r), is_known(r, text, ntext), venue_rank(r["venue"])
    rel = sorted((r for r in allr if r["score"] >= a.min_score),
                 key=lambda r: (-r["score"], -(r["cited"] or 0)))
    OUT.mkdir(parents=True, exist_ok=True)
    day = dt.date.today().isoformat()
    for r in allr:
        r["found_by"] = sorted(r["found_by"])
    (OUT / f"lit_search_{day}.json").write_text(json.dumps(
        {"date": day, "config": cfg, "n_total": len(allr), "relevant": rel}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    lines = [f"# Kết quả tìm tài liệu nhiều nguồn: {day}", "",
             f"{len(allr)} bài từ {a.since}; {len(rel)} bài liên quan (điểm ≥ {a.min_score}), "
             f"{sum(not r['known'] for r in rel)} bài chưa có trong docs.", "",
             "| điểm | năm | trích dẫn | hạng | tên | nơi đăng | id | đã có | tìm thấy qua |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rel:
        rid = f"doi:{r['doi']}" if r["doi"] else (f"arXiv:{r['arxiv']}" if r["arxiv"] else "")
        via = ", ".join(sorted({f.split(':')[0] + ':' + f.split(':')[1] for f in r["found_by"]}))
        lines.append(f"| {r['score']} | {r['year']} | {r['cited'] or ''} | {r['rank']} | {r['title'][:120]} | "
                     f"{r['venue'][:40]} | {rid} | {'✓' if r['known'] else ''} | {via} |")
    (OUT / f"lit_search_{day}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"total {len(allr)}, relevant {len(rel)} -> {OUT}/lit_search_{day}.md")


if __name__ == "__main__":
    main()
