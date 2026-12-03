"""Stage 2 of the unified registry: geometry of EVERY relaxed structure of every candidate, from the structure itself (nothing inherited from a parent).
Per pose: glycan core / outer clash atoms (6ARU glycans superposed on Domain III; r2_geom.analyse), clashes with domains I/II/IV, overlap with the EGF-binding site and the cetuximab epitope
(r2_ecd.analyse_ecd), contacts with residues that differ in mouse.   Reads round2/v3/poses.tsv, writes round2/v3/pose_geom.csv.      usage: python r6_geom.py [poses.tsv] [out.csv]   env NPROC (default 8)"""
import sys, os, csv, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r2_geom as g, r2_ecd as e
from multiprocessing import Pool
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{E}/round2/v3/pose_geom.csv"
poses = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else f"{E}/round2/v3/poses.tsv"), delimiter="\t"))
import tempfile
def heavy_copy(pdb):
    """copy of the complex without hydrogens: the 6ARU glycans have no hydrogens, and an H...C contact of 2.4 A is a tight van der Waals contact, not an overlap; heavy-atom overlaps are what matters"""
    fd, tmp = tempfile.mkstemp(suffix=".pdb", dir=os.environ.get("TMPDIR", "/tmp")); os.close(fd)
    with open(pdb) as fi, open(tmp, "w") as fo:
        for l in fi:
            if l.startswith(("ATOM", "HETATM")):
                el = l[76:78].strip() or l[12:16].strip().lstrip("0123456789")[:1]
                if el == "H": continue
            fo.write(l)
    return tmp
def one(p):
    try:
        a = g.analyse(p["pdb"], None); b = e.analyse_ecd(p["pdb"])
        tmp = heavy_copy(p["pdb"])
        try: ah = g.analyse(tmp, None)
        finally: os.remove(tmp)
        return dict(key=p["key"], tag=p["tag"], pdb=p["pdb"], glycan_core_clash=a["glycan_core_clash"], glycan_outer_clash=a["glycan_outer_clash"], glycan_core_clash_heavy=ah["glycan_core_clash"], glycan_outer_clash_heavy=ah["glycan_outer_clash"],
                    glycan_min=a["glycan_min"], glycan_min_heavy=ah["glycan_min"], mouse_diff_contacts=a["mouse_diff_contacts"],
                    dom_clash=b["dom_clash"], dom_near=b["dom_near"], n_contact=b["n_contact"], epi_egf=b["epi_egf"], epi_cet=b["epi_cet"], sup_rms=a["sup_rms"], contacted=";".join(map(str, b["contacted"])), error="")
    except Exception as ex:
        return dict(key=p["key"], tag=p["tag"], pdb=p["pdb"], error=repr(ex)[:200])
if __name__ == "__main__":
    with Pool(int(os.environ.get("NPROC", "8"))) as pool: res = pool.map(one, poses, chunksize=4)
    cols = list(dict.fromkeys(k for r in res for k in r))
    with open(OUT, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=cols, restval=""); w.writeheader(); w.writerows(res)
    print(len(res), "poses;", sum(1 for r in res if r["error"]), "errors ->", OUT)
