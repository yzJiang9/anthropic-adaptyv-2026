"""Parse Boltz-2 co-folds of the binder with the FULL EGFR extracellular domain (6ARU template, round2/boltz/ecd/out_*): i_pTM, complex ipLDDT, binder pose RMSD against the Domain-III complex
(superposed on Domain III), and accessibility: binder atoms within 4.5 A / 3.0 A of non-Domain-III residues. Output: round2/boltz/ecd/ecd_summary.csv
usage: python r3d_ecd_parse.py <selection json>   (python from the BindCraft module: needs biopython)"""
import sys, os, csv, glob, json, re, numpy as np
from Bio import PDB, Align
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
sel = json.load(open(sys.argv[1] if len(sys.argv) > 1 else f"{E}/submission/selection_DRAFT.json"))
au = {(r["backbone"], r["seq"]): r["variant"] for r in csv.DictReader(open(f"{E}/round2/audit/audit_table.csv"))}
P = PDB.PDBParser(QUIET=True)
def seq(ch): 
    from Bio.SeqUtils import seq1
    return "".join(seq1(r.get_resname()) for r in ch if r.id[0] == " ")
d3 = P.get_structure("d", f"{E}/data/EGFR_D3_306-484.pdb")[0]["A"]; d3seq = seq(d3)
rows = []
for d in sel:
    name = d["name"]; hits = glob.glob(f"{E}/round2/boltz/ecd/out_*/boltz_results_*/predictions/{name}/{name}_model_0.pdb")
    cj = glob.glob(f"{E}/round2/boltz/ecd/out_*/boltz_results_*/predictions/{name}/confidence_{name}_model_0.json")
    if not hits or not cj: rows.append(dict(name=name, status="missing")); continue
    c = json.load(open(cj[0])); m = P.get_structure("m", hits[0])[0]; A, B = m["A"], m["B"]
    ecd = [r for r in A if r.id[0] == " "]; es = seq(A); off = es.find(d3seq)
    if off < 0:
        al = Align.PairwiseAligner(); al.mode = "global"; a = al.align(es, d3seq)[0]; off = a.aligned[0][0][0] - a.aligned[1][0][0]
    d3res = ecd[off:off + len(d3seq)]; other = ecd[:off] + ecd[off + len(d3seq):]
    ref = f"{E}/round2/relaxed_v2/{d['parent_backbone']}__{au.get((d['parent_backbone'], d['sequence']), '')}_m1_relaxed.pdb"
    rmsd = ""
    if os.path.exists(ref):
        rm = P.get_structure("r", ref)[0]; rA, rB = rm["A"], rm["B"]
        ra = [r["CA"] for r in rA if r.id[0] == " "]; ca = [r["CA"] for r in d3res]; n = min(len(ra), len(ca))
        sup = PDB.Superimposer(); sup.set_atoms(ca[:n], ra[:n]); sup.apply(list(rB.get_atoms()))
        x = [r["CA"].coord for r in rB if r.id[0] == " "]; y = [r["CA"].coord for r in B if r.id[0] == " "]; k = min(len(x), len(y))
        rmsd = round(float(np.sqrt(np.mean([(p - q) @ (p - q) for p, q in zip(x[:k], y[:k])]))), 2)
    bat = np.array([a.coord for r in B if r.id[0] == " " for a in r]); oat = np.array([a.coord for r in other for a in r])
    dm = np.linalg.norm(bat[:, None, :] - oat[None, :, :], axis=2); dd = np.linalg.norm(bat[:, None, :] - np.array([a.coord for r in d3res for a in r])[None, :, :], axis=2)
    rows.append(dict(name=name, status="ok", ecd_iptm=round(c["iptm"], 3), ecd_ciplddt=round(c.get("complex_iplddt", float("nan")), 3), binder_rmsd_vs_D3_complex=rmsd,
                     n_binder_atoms_in_contact_D3=int((dd.min(axis=1) < 4.5).sum()), n_binder_atoms_clash_other_domains_lt3=int((dm.min(axis=1) < 3.0).sum()),
                     n_binder_atoms_contact_other_domains_lt45=int((dm.min(axis=1) < 4.5).sum()), min_dist_other_domains=round(float(dm.min()), 2)))
cols = ["name", "status", "ecd_iptm", "ecd_ciplddt", "binder_rmsd_vs_D3_complex", "n_binder_atoms_in_contact_D3", "n_binder_atoms_clash_other_domains_lt3", "n_binder_atoms_contact_other_domains_lt45", "min_dist_other_domains"]
with open(f"{E}/round2/boltz/ecd/ecd_summary.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
for r in rows: print({k: r.get(k, "") for k in cols})
