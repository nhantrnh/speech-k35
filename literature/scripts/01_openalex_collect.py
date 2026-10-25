"""Collect emotion papers 2021-2026 from selected venues via OpenAlex (title contains 'emotion' or similar)."""
import json, os, urllib.request, urllib.parse, time, re, sys
def get(u):
    for a in range(3):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": os.environ.get("OPENALEX_UA", "speech-ser-literature-script")}), timeout=90))
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:200]!r}"; time.sleep(5)
        except Exception as e:
            err = str(e); time.sleep(5)
    return {"error": err}
def abstract(inv):
    if not inv: return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)
# Information Fusion id lookup
VENUES = {
 # conferences
 "S4393918409": "Interspeech", "S4363608652": "ACL", "S4363608991": "EMNLP", "S4363608774": "NAACL",
 "S4210191458": "AAAI", "S4306419999": "IJCAI", "S4363608757": "ACM MM", "S4363606243": "NeurIPS",
 "S4306419637": "ICLR", "S4306419644": "ICML", "S4363607879": "ICASSP",
 # journals
 "S104780363": "IEEE Trans. Affective Computing", "S4210169297": "IEEE/ACM TASLP", "S5407042752": "IEEE TASLP (new)",
 "S128025751": "Speech Communication", "S91252481": "Computer Speech & Language", "S971171794": "Applied Acoustics",
 "S13144211": "Expert Systems with Applications", "S10169007": "Knowledge-Based Systems", "S45693802": "Neurocomputing",
 "S120629676": "IEEE Signal Processing Letters", "S900972176": "Eng. Appl. of AI", "S123019304": "Neural Networks",
 "S414566": "Pattern Recognition", "S137030581": "IEEE Trans. Multimedia", "S192650101": "Information Sciences",
 "S140556538": "Applied Soft Computing",
 "S19605986": "EURASIP JASMP", "S2485537415": "IEEE Access",
}
SPEECH = re.compile(r"speech|speaker|vocal|voice|acoustic|audio|spoken|utterance|paralinguist|prosod|wav2vec|hubert|wavlm|iemocap|msp-podcast|ravdess|meld|crema", re.I)
rows, failed = [], []
for sid, vname in VENUES.items():
    cursor, n = "*", 0
    while cursor:
        flt = f"primary_location.source.id:{sid},publication_year:2021-2026,title.search:emotion|emotional|affective|arousal|valence|paralinguistic"
        u = ("https://api.openalex.org/works?per_page=200&cursor=" + urllib.parse.quote(cursor) + "&filter=" + urllib.parse.quote(flt, safe=":,|")
             + "&select=id,doi,title,publication_year,cited_by_count,abstract_inverted_index,primary_location,type")
        d = get(u)
        if "error" in d:
            print(f"  !! {vname}: {d['error']}", flush=True); failed.append(vname); break
        for w in d["results"]:
            ab = abstract(w.get("abstract_inverted_index"))
            t = w.get("title") or ""
            if SPEECH.search(t) or SPEECH.search(ab):
                rows.append(dict(venue=vname, venue_id=sid, year=w["publication_year"], title=t, cited=w["cited_by_count"],
                                 doi=w.get("doi"), openalex=w["id"], abstract=ab))
                n += 1
        cursor = d["meta"].get("next_cursor")
        if not d["results"]: break
        time.sleep(0.2)
    print(f"{vname:32s} {n:4d}", flush=True)
json.dump(rows, open(sys.argv[1], "w"), ensure_ascii=False)
print("total:", len(rows), "| failed venues:", failed)
