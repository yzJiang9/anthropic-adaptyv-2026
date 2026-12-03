"""Cropping / glycan / mouse checks by geometry. For each stage-1 passing design: superpose the FULL human Domain III (6ARU 306-484) and its glycans onto the
cropped target used in design, then report (a) steric clashes with cropped-out residues, (b) extra contacts, (c) binder proximity to N-glycans,
(d) contacts with residues that differ in mouse (Q01279)."""
import sys, os, csv, glob, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts"); from r2lib import E, load_complex
from Bio import PDB
import warnings; warnings.filterwarnings("ignore")
P = PDB.PDBParser(QUIET=True)
full = P.get_structure("f", f"{E}/data/EGFR_D3_306-484.pdb")[0]["A"]
mouse = P.get_structure("m", f"{E}/data/EGFR_D3_306-484_mouse.pdb")[0]["A"]
aru = P.get_structure("a", f"{E}/data/6ARU.pdb")[0]
sugar = {"NAG", "BMA", "MAN", "FUC", "NDG"}
glyc = [(a, r.get_resname()) for c in aru if c.id in ("A", "D", "E") for r in c if r.get_resname() in sugar for a in r]
# core = the two sugars next to the Asn (rigid chitobiose); everything else is outer, flexible antenna
core = [(c.id == "A") or (r.id[1] in (1, 2)) for c in aru if c.id in ("A", "D", "E") for r in c if r.get_resname() in sugar for a in r]
diff = {r.id[1] for r, m in zip(full, mouse) if r.get_resname() != m.get_resname()}
def crop_numbers(patch):
    if patch is None: return [r.id[1] for r in full if r.id[0] == ' ']
    return [r.id[1] for r in P.get_structure("c", f"{E}/data/target_{patch}.pdb")[0]["A"] if r.id[0] == ' ']
def analyse(pdb, patch):
    T, B = load_complex(pdb); tres = [r for r in T if r.id[0] == ' ']; nums = crop_numbers(patch)
    n = min(len(tres), len(nums)); fr = {r.id[1]: r for r in full}
    fixed = [tres[i]["CA"] for i in range(n)]; moving = [fr[nums[i]]["CA"] for i in range(n)]
    sup = PDB.Superimposer(); sup.set_atoms(fixed, moving); rot, tran = sup.rotran
    rms = sup.rms
    bat = [a for r in B if r.id[0] == ' ' for a in r]; bxyz = np.array([a.coord for a in bat])
    def d(coords): return np.linalg.norm(bxyz[:, None, :] - coords[None, :, :], axis=2) if len(coords) else np.zeros((len(bxyz), 0))
    cut = set(nums); out_clash = out_tight = 0; extra = set(); mdiff = set(); diff_hot = 0
    for r in full:
        xyz = np.array([a.coord for a in r]) @ rot.T + tran if False else np.array([np.dot(a.coord, rot) + tran for a in r])
        dm = d(xyz).min(); inside = r.id[1] in cut
        if not inside:
            if dm < 2.2: out_clash += 1
            elif dm < 3.0: out_tight += 1
            if dm < 4.5: extra.add(r.id[1])
        if r.id[1] in diff and dm < 4.5: mdiff.add(r.id[1])
    gxyz = np.array([np.dot(a.coord, rot) + tran for a, _ in glyc]); gd = d(gxyz); cm = np.array(core)
    core_clash = int((gd[:, cm] < 2.5).any(axis=0).sum()); outer_clash = int((gd[:, ~cm] < 2.5).any(axis=0).sum())
    return dict(sup_rms=round(rms, 2), out_clash=out_clash, out_tight=out_tight, extra_contacts=len(extra), glycan_min=round(float(gd.min()), 2),
                glycan_clash=int((gd < 2.5).any(axis=0).sum()), glycan_core_clash=core_clash, glycan_outer_clash=outer_clash, mouse_diff_contacts=len(mdiff), mouse_diff=",".join(map(str, sorted(mdiff))))
if __name__ == "__main__":
    rows = []
    for f in sorted(glob.glob(f"{E}/round2/designs/stage1_s*.csv")): rows += [r for r in csv.DictReader(open(f)) if r["passed"] == "1"]
    out = f"{E}/round2/designs/geom.csv"; cols = ["backbone", "variant", "sup_rms", "out_clash", "out_tight", "extra_contacts", "glycan_min", "glycan_clash", "glycan_core_clash", "glycan_outer_clash", "mouse_diff_contacts", "mouse_diff"]
    w = csv.DictWriter(open(out, "w"), fieldnames=cols); w.writeheader()
    for r in rows:
        try: a = analyse(r["pdb"], r["backbone"].split("_")[1])
        except Exception as e: print("FAIL", r["backbone"], r["variant"], e); continue
        w.writerow(dict(backbone=r["backbone"], variant=r["variant"], **a))
    print("done", len(rows))
