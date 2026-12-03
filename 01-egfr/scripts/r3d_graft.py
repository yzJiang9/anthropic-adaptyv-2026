"""Tier-D part B (alternative to BoltzGen): graft docked His helices onto existing helical-bundle binder backbones.
Library = chain-B backbones of BoltzGen designs (boltzgen/complexes, Boltz-2 refolds) + one relaxed BindCraft/BC2 complex per backbone (round2/relaxed_v2). A docked pose = EGFR D3 (chain A)
+ ideal His helix (chain B, residues 1..L, His in the protonated rotamer). For every library backbone, every window of W consecutive residues is superposed (N,CA,C,O) onto every window of
the motif helix that contains all gate His; a graft is kept when the backbone RMSD <= RMSD_MAX, the rest of the scaffold has no clash with the target (backbone + CB >= 3.3 A from any target heavy atom)
or the N-glycan core (>= 3.5 A), and the mapped His positions are exposed (low CB neighbour count in the scaffold). Output: complex pdbs (chain A target in 6ARU frame, chain B scaffold backbone N,CA,C,O,CB;
window residues carry the motif side chains incl. protonated-His rotamers) + TSV with the geometry of every graft.
usage: python r3d_graft.py <pose.pdb> <name> <outdir> [topk=12]"""
import sys, os, glob, csv, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
from scipy.spatial import cKDTree
from Bio import PDB
import warnings; warnings.filterwarnings("ignore")
import r2_geom as G
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; BB = ("N", "CA", "C", "O")
RMSD_MAX = float(os.environ.get("RMSD_MAX", "0.7"))

def lib_files():
    fs = sorted(glob.glob(f"{E}/boltzgen/complexes/*.pdb"))
    seen = {}
    for f in sorted(glob.glob(f"{E}/round2/relaxed_v2/*_relaxed.pdb")): seen.setdefault(os.path.basename(f).split("__")[0], f)
    return fs + list(seen.values())

def virtual_cb(n, ca, c):
    b = ca - n; cc = c - ca; a = np.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca

def load_chain(pdb, chain="B"):
    m = PDB.PDBParser(QUIET=True).get_structure("x", pdb)[0]
    if chain not in m: return None
    res = [r for r in m[chain] if all(a in r for a in BB)]
    if not res: return None
    X = np.array([[r[a].coord for a in BB] + [r["CB"].coord if "CB" in r else virtual_cb(r["N"].coord, r["CA"].coord, r["C"].coord)] for r in res])
    return X, [r.get_resname() for r in res], res

def kabsch_batch(P, Qs):
    """P (n,3) fixed, Qs (m,n,3) mobile -> R (m,3,3), t (m,3), rmsd (m): R q + t ~ p"""
    pc = P.mean(0); Qc = Qs.mean(1); Pm = P - pc; Qm = Qs - Qc[:, None, :]
    H = np.einsum("mni,nj->mij", Qm, Pm); U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("mji,mkj->mik", Vt, U)))      # det(V U^T)
    D = np.zeros((len(Qs), 3, 3)); D[:, 0, 0] = 1; D[:, 1, 1] = 1; D[:, 2, 2] = d
    R = np.einsum("mji,mjk,mlk->mil", Vt, D, U)                        # V D U^T
    t = pc - np.einsum("mij,mj->mi", R, Qc)
    Q2 = np.einsum("mij,mnj->mni", R, Qm) + pc
    rmsd = np.sqrt(((Q2 - Pm - pc) ** 2).sum(2).mean(1))
    return R, t, rmsd

def main():
    pose, name, outd = sys.argv[1:4]; topk = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    os.makedirs(outd, exist_ok=True)
    m = PDB.PDBParser(QUIET=True).get_structure("p", pose)[0]
    tgt = [r for r in m["A"] if r.get_resname() in G.ONE_LETTER] if hasattr(G, "ONE_LETTER") else [r for r in m["A"] if r.id[0] == " "]
    tx = np.array([a.coord for r in tgt for a in r if a.element != "H"]); tree = cKDTree(tx)
    mot = load_chain(pose, "B"); MX, mnames, mres = mot; L = len(mnames)
    his = [i for i, n in enumerate(mnames) if n == "HIS"]
    # gate His = His within 5 A of target
    gate = [i for i in his if tree.query(np.array([a.coord for a in mres[i] if a.element != "H"]))[0].min() < 5.0]
    W = min(L, max(14, (max(gate) - min(gate)) + 5)); starts = [a for a in range(0, L - W + 1) if a <= min(gate) and a + W - 1 >= max(gate)]
    gx = np.array([a.coord for a, _ in G.glyc]); core = np.array(G.core); gtree_all = cKDTree(gx); gtree_core = cKDTree(gx[core])
    rows = []; out = []
    for f in lib_files():
        try: lc = load_chain(f, "B")
        except Exception: continue
        if lc is None: continue
        SX, snames, sres = lc; n = len(snames)
        if n < 50 or n > 85 or n < W: continue
        # all windows of the scaffold: (n-W+1, W, 4, 3)
        idx = np.arange(n - W + 1)[:, None] + np.arange(W)[None, :]
        Qs = SX[:, :4, :][idx].reshape(len(idx), W * 4, 3)
        # quick CA-geometry helicity prefilter: i->i+4 distance in a helix 5.9-6.5 A
        ca = SX[:, 1, :]; d4 = np.linalg.norm(ca[4:] - ca[:-4], axis=1)
        for a in starts:
            P = MX[a:a + W, :4, :].reshape(W * 4, 3)
            R, t, rmsd = kabsch_batch(P, Qs)
            for b in np.where(rmsd <= RMSD_MAX)[0]:
                Xn = np.einsum("ij,nkj->nki", R[b], SX) + t[b]            # whole scaffold in the docked frame (n,5,3)
                win = np.zeros(n, bool); win[b:b + W] = True
                pts = Xn[~win].reshape(-1, 3); dmin = tree.query(pts)[0].min() if len(pts) else 9.9
                if dmin < 3.3: continue
                gd_core = gtree_core.query(Xn[~win].reshape(-1, 3))[0].min(); gd_all = gtree_all.query(Xn[~win].reshape(-1, 3))[0].min()
                if gd_core < 3.5 or gd_all < 3.0: continue
                # His exposure: CB neighbours (other scaffold residues, |i-j|>1) within 10 A
                cb = Xn[:, 4, :]; hpos = [b + (h - a) for h in gate]
                nb = [int((np.linalg.norm(cb - cb[p], axis=1) < 10.0).sum()) - 1 for p in hpos]
                # contacts of the non-window scaffold with the target (CB within 8 A) and window contacts
                cont = int((tree.query_ball_point(Xn[~win][:, 4, :], 8.0) != [] ).sum()) if False else int(sum(len(x) > 0 for x in tree.query_ball_point(Xn[~win][:, 4, :], 8.0)))
                rows.append(dict(scaffold=os.path.basename(f), n=n, b=int(b), a=int(a), W=W, rmsd=round(float(rmsd[b]), 2), dmin=round(float(dmin), 2), gcore=round(float(gd_core), 1), gall=round(float(gd_all), 1),
                                 his_nb=";".join(map(str, nb)), his_nb_mean=round(float(np.mean(nb)), 1), ncont=cont, hpos=",".join(str(p + 1) for p in hpos)))
                out.append((f, R[b], t[b], b, a))
    rows_sorted = sorted(range(len(rows)), key=lambda i: (rows[i]["his_nb_mean"] > 13, rows[i]["his_nb_mean"] - 0.5 * min(rows[i]["ncont"], 12) + 10 * rows[i]["rmsd"]))
    print(name, "L", L, "gate His", gate, "W", W, "windows", starts, "grafts", len(rows), flush=True)
    keep = []; seen = set()
    for i in rows_sorted:
        key = (rows[i]["scaffold"].split("_")[0:3].__str__(), rows[i]["b"])
        if rows[i]["scaffold"] in seen: continue                         # one graft per backbone
        seen.add(rows[i]["scaffold"]); keep.append(i)
        if len(keep) >= topk: break
    cols = ["pose", "graft", "scaffold", "n", "b", "a", "W", "rmsd", "dmin", "gcore", "gall", "his_nb", "his_nb_mean", "ncont", "hpos", "pdb"]
    with open(f"{outd}/{name}_grafts.tsv", "w") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore"); w.writeheader()
        for k, i in enumerate(keep):
            f, R, t, b, a = out[i]; SX, snames, sres = load_chain(f, "B"); n = len(snames)
            gname = f"{name}_g{k:02d}"; path = f"{outd}/{gname}.pdb"
            write_graft(path, pose, MX, mres, mnames, SX, snames, sres, R, t, b, a, W)
            r = dict(rows[i]); r.update(pose=name, graft=gname, pdb=path); w.writerow(r)
            print(gname, r["scaffold"], r["n"], "rmsd", r["rmsd"], "his_nb", r["his_nb"], "ncont", r["ncont"], flush=True)

def write_graft(path, pose, MX, mres, mnames, SX, snames, sres, R, t, b, a, W):
    m = PDB.PDBParser(QUIET=True).get_structure("p", pose)[0]
    lines = []; k = 0
    def emit(rn, ch, num, atoms):
        nonlocal k
        for nm, xyz in atoms:
            k += 1; lines.append(f"ATOM  {k:5d} {nm:<4s} {rn} {ch}{num:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {nm[0]:>2s}")
    for r in m["A"]:
        if r.get_resname() in {"HOH"} or r.id[0] != " ": continue
        emit(r.get_resname(), "A", r.id[1], [(at.get_id(), at.coord) for at in r if at.element != "H"])
    lines.append("TER")
    Xn = np.einsum("ij,nkj->nki", R, SX) + t
    import r3d_motif as M
    for i in range(len(snames)):
        if b <= i < b + W:                                   # window: motif residue (backbone coincides within RMSD) with its side chain
            r = mres[i - b + a]; keep = M.STD[r.get_resname()].split()
            emit(r.get_resname(), "B", i + 1, [(nm, r[nm].coord) for nm in keep if nm in r])
        else:
            emit("ALA", "B", i + 1, [(nm, Xn[i, j]) for j, nm in enumerate(("N", "CA", "C", "O", "CB"))])
    lines.append("END"); open(path, "w").write("\n".join(lines) + "\n")
if __name__ == "__main__": main()
