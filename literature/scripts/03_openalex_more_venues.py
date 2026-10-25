import json, urllib.request, urllib.parse, time, re, sys
exec(open(sys.argv[2]).read().split("VENUES = {")[0])
SPEECH = re.compile(r"speech|speaker|vocal|voice|acoustic|audio|spoken|utterance|paralinguist|prosod|wav2vec|hubert|wavlm|iemocap|msp-podcast|ravdess|meld|crema", re.I)
rows = json.load(open(sys.argv[1]))
targets = ["IEEE Transactions on Pattern Analysis and Machine Intelligence", "Information Fusion",
           "IEEE Journal of Selected Topics in Signal Processing", "IEEE Transactions on Neural Networks and Learning Systems"]
for name in targets:
    src = get("https://api.openalex.org/sources?per_page=3&search=" + urllib.parse.quote(name))
    if "error" in src: print("!!", name, src["error"]); continue
    s0 = src["results"][0]; sid = s0["id"].split("/")[-1]; vname = s0["display_name"]
    tot = 0
    for y in range(2021, 2027):
        flt = f"primary_location.source.id:{sid},publication_year:{y},title.search:emotion|emotional|affective|arousal|valence|paralinguistic"
        d = get("https://api.openalex.org/works?per_page=200&filter=" + urllib.parse.quote(flt, safe=":,|") + "&select=id,doi,title,publication_year,cited_by_count,abstract_inverted_index")
        if "error" in d: print("  !!", vname, y, d["error"]); continue
        for w in d["results"]:
            ab = abstract(w.get("abstract_inverted_index")); t = w.get("title") or ""
            if SPEECH.search(t) or SPEECH.search(ab):
                rows.append(dict(venue=vname, venue_id=sid, year=y, title=t, cited=w["cited_by_count"], doi=w.get("doi"), openalex=w["id"], abstract=ab)); tot += 1
        time.sleep(0.3)
    print(f"{vname:60s} ({sid}) {tot}")
json.dump(rows, open(sys.argv[1], "w"), ensure_ascii=False)
print("rows:", len(rows))
