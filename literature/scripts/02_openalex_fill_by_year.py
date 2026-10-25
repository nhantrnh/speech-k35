import json, urllib.request, urllib.parse, time, re, sys
exec(open(sys.argv[2]).read().split("VENUES = {")[0])  # reuse get() and abstract()
SPEECH = re.compile(r"speech|speaker|vocal|voice|acoustic|audio|spoken|utterance|paralinguist|prosod|wav2vec|hubert|wavlm|iemocap|msp-podcast|ravdess|meld|crema", re.I)
rows = [r for r in json.load(open(sys.argv[1])) if r["venue"] not in ("Interspeech", "ICASSP", "IEEE Trans. Affective Computing", "IEEE Access")]
for sid, vname in [("S4393918409", "Interspeech"), ("S4363607879", "ICASSP"), ("S104780363", "IEEE Trans. Affective Computing"), ("S2485537415", "IEEE Access")]:
    tot = 0
    for y in range(2021, 2027):
        flt = f"primary_location.source.id:{sid},publication_year:{y},title.search:emotion|emotional|affective|arousal|valence|paralinguistic"
        u = ("https://api.openalex.org/works?per_page=200&filter=" + urllib.parse.quote(flt, safe=":,|")
             + "&select=id,doi,title,publication_year,cited_by_count,abstract_inverted_index")
        d = get(u)
        if "error" in d: print("  !!", vname, y, d["error"]); continue
        cnt = d["meta"]["count"]
        k = 0
        for w in d["results"]:
            ab = abstract(w.get("abstract_inverted_index")); t = w.get("title") or ""
            if SPEECH.search(t) or SPEECH.search(ab):
                rows.append(dict(venue=vname, venue_id=sid, year=y, title=t, cited=w["cited_by_count"], doi=w.get("doi"), openalex=w["id"], abstract=ab)); k += 1
        tot += k
        print(f"  {vname} {y}: matched {cnt} (fetched {len(d['results'])}{' TRUNCATED' if cnt > 200 else ''}), speech-related {k}", flush=True)
        time.sleep(0.3)
    print(f"{vname:32s} {tot:4d}")
json.dump(rows, open(sys.argv[1], "w"), ensure_ascii=False)
print("total rows:", len(rows))
