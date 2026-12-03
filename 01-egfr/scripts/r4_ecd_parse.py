"""Parse full-ECD Boltz-2 co-folds for designs listed in a TSV (name, seq, ref_pdb = relaxed D3 complex): i_pTM, binder pose vs the D3 complex (superposed on Domain III), clashes/contacts with other domains.
usage: python r4_ecd_parse.py <todo.tsv> <ecd dir, e.g. round2/boltz/ecd2> <out csv>"""
import sys, os, csv, glob, json, numpy as np
from Bio import PDB, Align
from Bio.SeqUtils import seq1
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; P = PDB.PDBParser(QUIET=True)
rows_in = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.strip()]; base = sys.argv[2]
seq = lambda ch: "".join(seq1(r.get_resname()) for r in ch if r.id[0] == " ")
d3 = P.get_structure("d", f"{E}/data/EGFR_D3_306-484.pdb")[0]["A"]; d3seq = seq(d3); out = []
import re
HUM_ECD = re.search(r"id: A\n\s+sequence: (\S+)", open(f"{E}/round2/boltz/ecd/in_0/egfr_phgate_01.yaml").read()).group(1); HUM_OFF = HUM_ECD.find(d3seq); assert HUM_OFF == 302, HUM_OFF
for name, _, ref in rows_in:
    hit = glob.glob(f"{base}/out_*/boltz_results_*/predictions/{name}/{name}_model_0.pdb"); cj = glob.glob(f"{base}/out_*/boltz_results_*/predictions/{name}/confidence_{name}_model_0.json")
    if not hit or not cj: out.append(dict(name=name, status="missing")); continue
    c = json.load(open(cj[0])); m = P.get_structure("m", hit[0])[0]; A, B = m["A"], m["B"]; ecd = [r for r in A if r.id[0] == " "]; es = seq(A)
    off = HUM_OFF      # Domain III offset in the ECD, taken from the HUMAN template sequence (human and mouse ECD inputs are 1:1 aligned, same length); a sequence search fails for mouse (12 % differences)
    d3res = ecd[off:off + len(d3seq)]; other = ecd[:off] + ecd[off + len(d3seq):]
    rmsd = ""
    if os.path.exists(ref):
        rm = P.get_structure("r", ref)[0]; rA, rB = rm["A"], rm["B"]; ra = [r["CA"] for r in rA if r.id[0] == " "]; ca = [r["CA"] for r in d3res]; n = min(len(ra), len(ca))
        sup = PDB.Superimposer(); sup.set_atoms(ca[:n], ra[:n]); sup.apply(list(rB.get_atoms()))
        x = [r["CA"].coord for r in rB if r.id[0] == " "]; y = [r["CA"].coord for r in B if r.id[0] == " "]; k = min(len(x), len(y))
        rmsd = round(float(np.sqrt(np.mean([(p - q) @ (p - q) for p, q in zip(x[:k], y[:k])]))), 2)
    bat = np.array([a.coord for r in B if r.id[0] == " " for a in r]); oat = np.array([a.coord for r in other for a in r]); dat = np.array([a.coord for r in d3res for a in r])
    dm = np.linalg.norm(bat[:, None] - oat[None], axis=2); dd = np.linalg.norm(bat[:, None] - dat[None], axis=2)
    out.append(dict(name=name, status="ok", ecd_iptm=round(c["iptm"], 3), ecd_ciplddt=round(c.get("complex_iplddt", float("nan")), 3), binder_rmsd_vs_D3_complex=rmsd, n_binder_atoms_in_contact_D3=int((dd.min(axis=1) < 4.5).sum()),
                    n_binder_atoms_clash_other_domains_lt3=int((dm.min(axis=1) < 3.0).sum()), n_binder_atoms_contact_other_domains_lt45=int((dm.min(axis=1) < 4.5).sum()), min_dist_other_domains=round(float(dm.min()), 2)))
cols = ["name", "status", "ecd_iptm", "ecd_ciplddt", "binder_rmsd_vs_D3_complex", "n_binder_atoms_in_contact_D3", "n_binder_atoms_clash_other_domains_lt3", "n_binder_atoms_contact_other_domains_lt45", "min_dist_other_domains"]
with open(sys.argv[3], "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(out)
print(sum(1 for r in out if r["status"] == "ok"), "of", len(out), "parsed ->", sys.argv[3])
