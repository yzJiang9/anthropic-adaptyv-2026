#!/usr/bin/env python
"""Step 10: fetch bibliographic metadata + abstracts (Europe PMC REST, which mirrors PubMed) and, when the article is open access
with a PMCID, the full text XML (cached OUTSIDE the project tree, in the directory given by --cache) so that claims can be checked
against the actual text.  Writes references/complexes/literature_metadata.json (metadata + abstract + fetch time only; no full text).
Usage: python 10_fetch_literature.py --cache DIR PMID [PMID ...]
"""
import requests, json, sys, os, time, datetime, argparse, re, html
EP = "https://www.ebi.ac.uk/europepmc/webservices/rest"
ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--out", default="/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/references/complexes/literature_metadata.json")
ap.add_argument("pmids", nargs="+")
a = ap.parse_args()
os.makedirs(a.cache, exist_ok=True)
meta = {}
if os.path.exists(a.out):
    meta = json.load(open(a.out))
for pm in a.pmids:
    r = requests.get(f"{EP}/search", params=dict(query=f"EXT_ID:{pm} AND SRC:MED", resultType="core", format="json"), timeout=60)
    r.raise_for_status()
    res = r.json()["resultList"]["result"]
    if not res:
        meta[pm] = dict(pmid=pm, error="not found in Europe PMC")
        print(pm, "NOT FOUND"); continue
    x = res[0]
    rec = dict(pmid=pm, pmcid=x.get("pmcid"), doi=x.get("doi"), title=x.get("title"), journal=x.get("journalTitle"), year=x.get("pubYear"),
               authors=x.get("authorString"), is_open_access=x.get("isOpenAccess"), abstract=x.get("abstractText"),
               europepmc_url=f"https://europepmc.org/article/MED/{pm}", fetched_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               fulltext_fetched=False)
    if x.get("pmcid"):
        # full text from the free PMC archive (HTML -> plain text); cached outside the project tree, never copied into it
        fp = os.path.join(a.cache, f"{x['pmcid']}.txt")
        if not os.path.exists(fp):
            rr = requests.get(f"https://pmc.ncbi.nlm.nih.gov/articles/{x['pmcid']}/", timeout=120,
                              headers={"User-Agent": "tnf-alpha-research-fetch/1.0"})
            if rr.status_code == 200:
                t = re.sub(r"<script.*?</script>|<style.*?</style>|<nav.*?</nav>|<header.*?</header>|<footer.*?</footer>", "", rr.text, flags=re.S)
                t = re.sub(r"<(p|div|h[1-6]|li|tr|br|section|caption|figcaption)[^>]*>", "\n", t)
                t = re.sub(r"<[^>]+>", " ", t)
                t = html.unescape(re.sub(r"[ \t\r\f\v]+", " ", t))
                t = re.sub(r"\n\s*\n+", "\n", t)
                open(fp, "w").write(t)
                rec["fulltext_fetched"] = True
            time.sleep(1.0)
        else:
            rec["fulltext_fetched"] = True
        rec["fulltext_source"] = f"https://pmc.ncbi.nlm.nih.gov/articles/{x['pmcid']}/"
    meta[pm] = rec
    print(pm, x.get("pmcid"), x.get("pubYear"), (x.get("title") or "")[:90], "| OA:", x.get("isOpenAccess"), "| fulltext:", rec["fulltext_fetched"])
    time.sleep(0.3)
json.dump(meta, open(a.out, "w"), indent=1)
