"""Shared helpers for independent complex verification (independent of scripts/epitopes/*).

* neutral User-Agent only (project rule 10: no personal identifiers anywhere in requests or files)
* every network fetch is cached under scripts/verification/complexes/cache/ and logged (UTC, status, bytes, sha256)
* official sequences copied from the archived challenge specification, NOT imported from the primary analysis code
"""
import os, json, time, hashlib, datetime, re
import requests

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
VDIR = f"{PROJ}/scripts/verification/complexes"
CACHE = f"{VDIR}/cache"
RES = f"{VDIR}/results"
RAW = f"{PROJ}/references/complexes/raw"
UA = "tnf-alpha-research-fetch/1.0"
os.makedirs(CACHE, exist_ok=True); os.makedirs(RES, exist_ok=True)

HUMAN = ("VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLDFAESGQVYFGIIAL")
MOUSE = ("LRSSSQNSSDKPVAHVVANHQVEEQLEWLSQRANALLANGMDLKDNQLVVPADGLYLVYSQVLFKGQGCPDYVLLTHTVSRFAISYQEKVNLLSAVKSPCPKDTPEGAELKPWYEPIYLGGVFQLEKGDQLSAEVNLPKYLDFAESGQVYFGVIAL")
assert len(HUMAN) == 157 and len(MOUSE) == 156
H_OFF, M_OFF = 76, 79            # UniProt = mature + 76 (human P01375) ; UniProt = mature + 79 (mouse P06804)

THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
         "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
         "MSE": "M"}


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_cmd(msg, path=None):
    path = path or f"{RES}/commands_and_fetch.log"
    with open(path, "a") as fh:
        fh.write(f"{now_utc()}\t{msg}\n")


def fetch(url, params=None, method="GET", json_body=None, accept=None, tag=None, max_age=None, timeout=60, binary=False):
    """Cached HTTP fetch.  Returns (status, text_or_bytes, cache_path).  Never sends credentials or personal data."""
    key = hashlib.sha256(json.dumps([url, params, method, json_body], sort_keys=True).encode()).hexdigest()[:24]
    name = (tag or re.sub(r"[^A-Za-z0-9]+", "_", url)[-60:]) + "_" + key
    path = f"{CACHE}/{name}.bin"
    meta = path + ".meta.json"
    if os.path.exists(path) and os.path.exists(meta):
        m = json.load(open(meta))
        if max_age is None or time.time() - m.get("t", 0) < max_age:
            data = open(path, "rb").read()
            return m["status"], (data if binary else data.decode("utf-8", "replace")), path
    headers = {"User-Agent": UA}
    if accept:
        headers["Accept"] = accept
    time.sleep(0.25)    # politeness
    r = requests.request(method, url, params=params, json=json_body, headers=headers, timeout=timeout)
    data = r.content
    open(path, "wb").write(data)
    json.dump(dict(url=r.url if method == "GET" else url, status=r.status_code, t=time.time(), utc=now_utc(), bytes=len(data),
                   sha256=hashlib.sha256(data).hexdigest(), method=method), open(meta, "w"))
    with open(f"{CACHE}/fetch_log.tsv", "a") as fh:
        fh.write(f"{now_utc()}\t{method}\t{r.url if method=='GET' else url}\t{r.status_code}\t{len(data)}\t{hashlib.sha256(data).hexdigest()}\n")
    return r.status_code, (data if binary else data.decode("utf-8", "replace")), path


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def human_mouse_map():
    """My own global alignment of the two official mature sequences -> dict human_mature(1-based) -> mouse_mature(1-based) (aligned columns only).
    Cross-checked against a closed-form rule (mouse = human for <=71, human-1 for >=73, T72 = gap)."""
    from Bio import Align
    from Bio.Align import substitution_matrices
    al = Align.PairwiseAligner()
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.mode = "global"; al.open_gap_score = -10; al.extend_gap_score = -0.5
    aln = al.align(HUMAN, MOUSE)[0]
    h2m = {}
    for (h0, h1), (m0, m1) in zip(*aln.aligned):
        for k in range(h1 - h0):
            h2m[h0 + k + 1] = m0 + k + 1
    return h2m


def rule_h2m(h):
    return None if h == 72 else (h if h < 72 else h - 1)
