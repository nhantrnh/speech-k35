import re, html, json, urllib.request, sys, collections
TOK = re.compile(r'<h4 class="w3-center">(.*?)</h4>|<a class="w3-text" href="([a-z0-9_]+_interspeech\.html)">\s*<p>\s*(.*?)<br>\s*<span[^>]*>\s*(.*?)\s*</span>', re.S)
clean = lambda s: " ".join(html.unescape(re.sub("<.*?>", "", s)).split())
EMO = re.compile(r"emotion|emotional|affect|paralinguist|sentiment|arousal|valence", re.I)
allp = []
for y in range(2021, 2027):
    url = f"https://www.isca-archive.org/interspeech_{y}/index.html"
    try:
        page = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=90).read().decode("utf-8", "ignore")
    except Exception as e:
        print(y, "ERROR", e); continue
    session, papers = None, []
    for h4, href, title, authors in TOK.findall(page):
        if h4: session = clean(h4); continue
        papers.append(dict(year=y, session=session, title=clean(title), authors=clean(authors), url=f"https://www.isca-archive.org/interspeech_{y}/{href}"))
    emo = [p for p in papers if EMO.search(p["title"]) or (p["session"] and EMO.search(p["session"]))]
    print(f"{y}: {len(papers):5d} papers, {len(emo):4d} emotion-related (title or session)")
    allp += emo
json.dump(allp, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
print("total emotion-related:", len(allp))
ses = collections.Counter((p["year"], p["session"]) for p in allp if p["session"] and EMO.search(p["session"]))
print("\nemotion-themed sessions:")
for (y, s), n in sorted(ses.items()): print(f"  {y} | {n:3d} | {s}")
