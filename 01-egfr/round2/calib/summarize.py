"""Collect csv/rep*_*.csv + csv/extra_rep*.csv into summary.tsv and print markdown tables. Needs the module env (Biopython, numpy)."""
import csv, glob, json, os, re, warnings, numpy as np
warnings.filterwarnings("ignore")
from Bio import PDB
D = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/calib"

# id -> (class, source label, resolution, label/evidence one-liner)
POS = "POS_acid"   # binding stronger when His protonated (same direction as the design goal)
POSW = "POS_base"  # pH-dependent via His but binding weaker when protonated (opposite sign; expect ddG_pH > 0)
NEG0 = "NEG_noHis" # no interface His within 5 A: script returns blank
NEGH = "NEUT_His"  # interface His present, pH-independence only weakly documented / pH-relaxed
INFO = {
 "4N0U_Fc": (POS, "4N0U", "3.8", "human FcRn-Fc (ternary w/ HSA); Fc His310/433/435; binds pH 6.0, none at 7.4"),
 "1I1A_Fc": (POS, "1I1A", "2.8", "rat FcRn-heterodimeric Fc; Fc His310/433/435; pH-dependent (Martin 2001 title)"),
 "1FRT_Fc": (POS, "1FRT", "4.5", "rat FcRn-Fc; same His; 4.5 A, low confidence geometry"),
 "4N0U_HSA": (POS, "4N0U", "3.8", "human FcRn-HSA (ternary); pH-dependent but HSA His are NOT the direct switch (FcRn His161 is, Oganesyan 2014)"),
 "4N0F_HSA": (POS, "4N0F", "3.02", "human FcRn-HSA copy 1; HSA as chain B (see 4N0U_HSA note)"),
 "4N0F_HSAc2": (POS, "4N0F", "3.02", "human FcRn-HSA copy 2; HSA as chain B"),
 "4N0F_FcRn": (POS, "4N0F", "3.02", "same complex, FcRn(+b2m) as chain B: contains FcRn His161, the direct pH contributor"),
 "4K71_HSA": (POS, "4K71", "2.4", "FcRn-HSA(K573P, high-affinity variant) copy 1, HSA as B; pH-dependent (Schmidt 2013), His networks internal to each protein"),
 "4K71_HSAc2": (POS, "4K71", "2.4", "FcRn-HSA(K573P) copy 2, HSA as B"),
 "4K71_FcRn": (POS, "4K71", "2.4", "same, FcRn(+b2m) as chain B (FcRn His161)"),
 "7WN8_BC31M5": (POS, "7WN8", "2.8", "anti-CD47 BC31M5 Fv-CD47, WEAK pH dependence (1.9x); L-chain His33/50/92; Zn-bridged in crystal"),
 "7WN8_BC31M5c2": (POS, "7WN8", "2.8", "same, second copy"),
 "7WN8_BC31M4mod": (POS, "7WN8", "2.8", "MODEL: BC31M5 with HCDR3 T108A = BC31M4 (42.7x pH dependence); not a crystal structure"),
 "3BPS_EGFA": (POS, "3BPS", "2.41", "PCSK9-LDLR EGF-A, EGF-A His306 salt bridge to PCSK9 Asp374; pH dependence NOT verified in session"),
 "5B71_Fv": (POSW, "5B71", "2.11", "SKY59 Fv vs C5 MG1; binds pH 7.4 (0.15 nM), 1105x weaker pH 5.8; Fv-side His as chain B"),
 "5B71_C5": (POSW, "5B71", "2.11", "same, C5 MG1 (His70/72/110) as chain B"),
 "5B71_Fvc2": (POSW, "5B71", "2.11", "second copy, Fv as B"),
 "5B71_C5c2": (POSW, "5B71", "2.11", "second copy, MG1 as B"),
 "1BRS_barnase": (POSW, "1BRS", "2.0", "barnase His102 - barstar Asp39; binding lost on His102 protonation (pKa 6.4), copy 1"),
 "1BRS_barnasec2": (POSW, "1BRS", "2.0", "barnase-barstar copy 2"),
 "1YQV_HyHEL5_HEL": (NEG0, "1YQV", "1.7", "HyHEL-5 Fv - lysozyme; no interface His; pH dependence not measured here"),
 "3HFL_HyHEL10_HEL": (NEG0, "3HFL", "2.65", "OBSOLETE entry (superseded); HyHEL-10-HEL; kept for completeness, not counted"),
 "1ZVH_VHH_HEL": (NEG0, "1ZVH", "1.5", "VHH D2-L24 - lysozyme; no interface His"),
 "5IWL_5F9_CD47": (NEG0, "5IWL", "2.8", "Hu5F9 diabody-CD47; no interface His; Hu5F9 'no pH dependence' (Li 2023 JHO)"),
 "1EMV_E9_Im9": (NEG0, "1EMV", "1.7", "colicin E9 DNase-Im9; no interface His"),
 "1GRN_Cdc42_GAP": (NEG0, "1GRN", "2.1", "Cdc42-GAP (GDP/AlF3 removed); no interface His"),
 "1GCQ_SH3_SH3": (NEG0, "1GCQ", "1.68", "Grb2 SH3 - Vav SH3; no interface His"),
 "4G0N_RBD_Ras": (NEG0, "4G0N", "2.45", "Raf RBD as B vs Ras; no His in RBD interface"),
 "1VFB_HEL_D13": (NEG0, "1VFB", "1.8", "HEL as B vs D1.3 Fv; HEL has no interface His"),
 "1VFB_D13_HEL": (NEGH, "1VFB", "1.8", "D1.3 Fv as B (VL His30 at interface); pH dependence not documented"),
 "4G0N_Ras_RBD": (NEGH, "4G0N", "2.45", "Ras as B (His27 ~4.8 A from RBD, peripheral); pH dependence not documented"),
 "1ACB_chymotrypsin_eglin": (NEGH, "1ACB", "2.0", "chymotrypsin His57 - eglin c; association 'virtually pH-independent' pH 5.0-7.4 (kinetics only)"),
 "1L6X_Fc_ZprotA": (NEGH, "1L6X", "1.65", "Fc His310/433/435 - protein A Z34C; protein A binding held pH 6-8 (purification practice), not verified"),
 "1FC2_Fc_ProtA": (NEGH, "1FC2", "2.8", "Fc - protein A B-domain; as above"),
 "7Q15_Fc_MSTHN": (NEGH, "7Q15", "3.3", "efgartigimod Fc-MST-HN - FcRn; engineered to bind at pH 7.4 too (pH-relaxed)"),
}

def gate_his(pdb):
    m = PDB.PDBParser(QUIET=True).get_structure("x", pdb)[0]
    T = [a.coord for r in m["A"] if r.id[0] == " " for a in r]; T = np.array(T)
    out = []
    for r in m["B"]:
        if r.id[0] == " " and r.get_resname() == "HIS":
            if min(np.linalg.norm(T - a.coord, axis=1).min() for a in r) < 5.0: out.append(r.id[1])
    return out

def num(x):
    try: return float(x)
    except Exception: return None

rows = {}
for f in sorted(glob.glob(f"{D}/csv/rep*_*.csv")) + sorted(glob.glob(f"{D}/csv/extra_rep*.csv")):
    m = re.search(r"(?:rep|extra_rep)(\d+)", os.path.basename(f)); rep = int(m.group(1))
    for r in csv.DictReader(open(f)):
        i = re.sub(r"^calib__|_AB_relaxed\.pdb$", "", os.path.basename(r["pdb"]))
        rows.setdefault(i, {})[rep] = r

summary = []
for i, (cls, src, res, ev) in INFO.items():
    if i not in rows: summary.append(dict(id=i, cls=cls, src=src, res=res, ev=ev, status="NO RESULT")); continue
    reps = rows[i]; r1 = reps.get(1) or list(reps.values())[0]
    mp = json.load(open(f"{D}/{i}_AB.map.json"))
    byn = {n: (c, o, ic, rn) for n, c, o, ic, rn in mp["B"]}
    rel = r1["pdb"]
    gh = gate_his(rel) if os.path.exists(rel) else []
    his = ",".join(f"{byn[n][0]}{byn[n][1]}" for n in gh if n in byn)
    ddg = [num(r["ddG_pH"]) for k, r in sorted(reps.items()) if num(r["ddG_pH"]) is not None]
    dm = [num(r["ddG_mean"]) for k, r in sorted(reps.items()) if num(r["ddG_mean"]) is not None]
    summary.append(dict(id=i, cls=cls, src=src, res=res, ev=ev, status="ok", n_his=int(r1["n_gate_his"]), his=his,
        acid=int(r1["his_acid_contacts"]), salt=int(r1["salt_pH_indep"]),
        dGn=num(r1["dG_neutral"]), dGp=num(r1["dG_prot"]), ddg1=num(r1["ddG_pH"]), dm1=num(r1["ddG_mean"]),
        spn=num(r1["dG_n_spread"]), spp=num(r1["dG_p_spread"]),
        ddg_reps=ddg, dm_reps=dm,
        ddg_mean=float(np.mean(ddg)) if ddg else None, ddg_sd=float(np.std(ddg, ddof=1)) if len(ddg) > 1 else None,
        dm_mean=float(np.mean(dm)) if dm else None, nreps=len(reps)))
json.dump(summary, open(f"{D}/summary.json", "w"), indent=1)

def f(x, d=1): return "" if x is None else f"{x:.{d}f}"
print("| id | PDB (res A) | class | n_his | interface His (src numbering) | his_acid | salt | dG_neutral | dG_prot | ddG_pH min (rep1) | ddG_mean (rep1) | spread n / p | ddG_pH min, 3 reps | mean +- SD |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for s in summary:
    if s["status"] != "ok": print(f"| {s['id']} | {s['src']} | {s['cls']} | NO RESULT |"); continue
    reps = "/".join(f(x) for x in s["ddg_reps"])
    print(f"| {s['id']} | {s['src']} ({s['res']}) | {s['cls']} | {s['n_his']} | {s['his']} | {s['acid']} | {s['salt']} | {f(s['dGn'])} | {f(s['dGp'])} | {f(s['ddg1'])} | {f(s['dm1'])} | {f(s['spn'])} / {f(s['spp'])} | {reps} | {f(s['ddg_mean'])} +- {f(s['ddg_sd'])} |")
