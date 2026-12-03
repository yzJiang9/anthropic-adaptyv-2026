import requests, json, datetime, sys
URL="https://search.rcsb.org/rcsbsearch/v2/query"
H="VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLDFAESGQVYFGIIAL"
M="LRSSSQNSSDKPVAHVVANHQVEEQLEWLSQRANALLANGMDLKDNQLVVPADGLYLVYSQVLFKGQGCPDYVLLTHTVSRFAISYQEKVNLLSAVKSPCPKDTPEGAELKPWYEPIYLGGVFQLEKGDQLSAEVNLPKYLDFAESGQVYFGVIAL"
res={"queried_utc":datetime.datetime.now(datetime.timezone.utc).isoformat()}
allids=set()
for nm,s in [("human",H),("mouse",M)]:
    qq={"query":{"type":"terminal","service":"sequence","parameters":{"evalue_cutoff":1,"identity_cutoff":0.4,"sequence_type":"protein","value":s}},
        "return_type":"polymer_entity","request_options":{"paginate":{"start":0,"rows":1000},"results_content_type":["experimental"]}}
    r=requests.post(URL,json=qq,timeout=120); r.raise_for_status()
    ids=[x["identifier"] for x in r.json()["result_set"]]
    res[nm]=ids; allids|={i.split("_")[0] for i in ids}; print(nm,len(ids))
res["entries"]=sorted(allids)
json.dump(res,open(sys.argv[1],"w"),indent=1); print(len(allids))
