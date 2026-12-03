#!/usr/bin/env python
"""ph_microstates_gb.py - task D3 part B: a COUPLED, tautomer-resolved microstate proxy for the pH dependence of binding.
EXPLORATORY AND UNCALIBRATED.  It is a second, independent proxy next to the project's PROPKA linkage P; where the two disagree, the
disagreement is the result (see tables/ph_predictor_disagreement_v3.tsv and reports/redesign_20261010/D3_report.md).
No experimental pH data enters anywhere; nothing here is an experimental conclusion.

=====================================================================================================================================
METHOD
=====================================================================================================================================
Sign convention (whole project): ddG = dG_bind(pH 6.0) - dG_bind(pH 7.4);  POSITIVE = binding WEAKER at pH 6.0 (the wanted direction).

1. SITES.  Chosen once on the COMPLEX and then applied to every subsystem, so that the same sites titrate in the complex, in the free
   binder and in the free target (required for the thermodynamic cycle):
     - every His of the binder or of the target whose side-chain heavy atoms come within 12 A of the partner;
     - every Asp/Glu within 8 A of the partner or within 8 A of one of those His (side-chain heavy atoms);
     - chain-terminal residues are NEVER sites (the Amber terminal templates NALA.../CALA... carry different charges than the
       in-chain templates, so a terminal site would not be comparable with its model compound);
     - the chain termini themselves are NOT titratable sites in either variant of this module.  `--termini charged` (main) keeps the
       Modeller default NH3+ / COO- as FIXED charges; `--termini neutralised` zeroes the charges of the terminal groups
       (N,H1,H2,H3 / C,O,OXT) as a SENSITIVITY test.  Neither variant titrates a terminus - the termini-on/off titration exists only
       on the PROPKA side (scripts/quality/ph_free_state_sources.py).  This is a known gap, stated, not hidden.
     - at most --max-sites (default 14) sites, ranked by distance to the partner; the dropped ones are listed in the output.
   States: His = HID, HIE, HIP (reference HIE);  Asp = ASP(-)/ASH(0);  Glu = GLU(-)/GLH(0) (reference = charged).  syn/anti ignored.

2. ENERGIES.  Heavy-atom coordinates are FIXED at the input structure (no conformational response - the same rigid-structure limitation
   as P).  ONE 'common atomic model' per system: every site residue is built in its FULLY PROTONATED form (HIP / ASH / GLH) with
   OpenMM Modeller + amber14-all.xml (ff14SB), so every titratable proton exists as an atom; hydrogens are then minimised with all
   heavy atoms restrained at 1000 kcal/mol/A^2 (the stage-1 restraint of scripts/quality/relax_restrained.py).  A microstate is
   represented by a CHARGE VECTOR on that one atomic model: the charges of a site residue are replaced by the ff14SB template charges
   of the requested state and the protons that the state does not have get charge 0 (they keep their GB volume).  This is the same
   'one common atomic model for all protonation states' approximation that scripts/ph/apbs_linkage.py makes with PDB2PQR --noopt.
   Solvation: implicit GBn2 = Amber igb=8 (openmm.app.internal.customgbforces.GBSAGBn2Force, SA='ACE'), solvent dielectric 78.5,
   0.15 M 1:1 salt entering as the Debye kappa with OpenMM's own conversion (amberprmtopfile.py:267), cut-off 2.0 nm for both the
   NonbondedForce and the GB pair term, NonbondedForce reaction-field dielectric set to 1 so that ALL solvent screening comes from GB.
   (The ForceField route `implicit/gbn2.xml` is NOT used: in OpenMM 8.0 it has no salt parameter.)
   SOLUTE DIELECTRIC: with salt the GBn2 prefactor is (1/eps_in - exp(-kappa*f)/eps_out), which is NOT a single multiple of
   (1/eps_in - 1/eps_out); but it is exactly separable, E_GB(eps_in) = S/eps_in + K/eps_out with S and K independent of eps_in.
   The energy context therefore carries TWO GBn2 forces, eps_in = 1 and eps_in = 2, in separate force groups; S = 2(E1 - E2) and
   K = 2E2 - E1 are then exact, so the energy at ANY eps_in follows from one evaluation:
        dE(eps_in) = dE_coulomb/eps_in + S/eps_in + K
   i.e. the direct Coulomb term is screened by the same eps_in (PB-like convention, matching the project's APBS pdie); eps_in = 1
   reproduces plain GB with unscreened Coulomb.  eps_in = 4 is the main setting (declared, same as apbs_linkage.py), 2 and 8 are the
   sensitivity settings.  The charge-independent GBn2 nonpolar (ACE) term cancels in every energy DIFFERENCE used here.
   The exactness of the two-group separation is checked numerically against a directly built eps_in = 4 force
   (ph_gb_validation_v3.tsv, test `dielectric_separation`).

   Because the Coulomb and the GBn2 polarisation energies are both EXACTLY QUADRATIC in the charges (GBn2 Born radii depend on the
   geometry only), the energy of any microstate is exactly
        E(s) = E_ref + sum_i dE_i(s_i) + sum_{i<j} W_ij(s_i, s_j)
   with  dE_i(s)   = E(site i in state s, all other sites in reference) - E_ref
         W_ij(s,s')= E(i=s, j=s') - E(i=s) - E(j=s') + E_ref.
   There is NO three-body term: this is a property of the energy model, not an approximation, and it is verified numerically
   (validation test `three_body_closure`).  Cost: 1 + sum_i(|S_i|-1) + sum_{i<j}(|S_i|-1)(|S_j|-1) single-point evaluations.

3. MODEL COMPOUNDS.  For every site, the residue is cut out with its own coordinates and capped (ACE from residue i-1: CA->CH3, C, O;
   NME from residue i+1: N, CA->CH3) and run through the identical procedure (same force field, same GBn2, same salt, same hydrogen
   minimisation).  The intrinsic pKa of a site is
        pKa_int(i) = pKa_model(i) - [ dE_i(prot, protein) - dE_i(prot, model) ] / (RT ln10)
   with dE_i(prot, X) = E(site protonated) - E(site in reference state) in system X (all other sites at reference).  pKa_model values
   USED (not fitted, not validated here): His 6.5, Asp 3.9, Glu 4.3 (the task's values; apbs_linkage.py uses 6.5 / 3.8 / 4.5).
   The HID/HIE tautomer free-energy difference is NOT taken from the literature: it is dE_i(HID, model compound) itself, i.e. the
   same GB setting.  The protein-specific tautomer term is dE_i(HID, protein) (the model part is contained in it by construction).
   By construction pKa_int of an isolated model compound equals pKa_model exactly; this is checked numerically
   (validation test `model_compound_reproduces_pka`).

4. MICROSTATE FREE ENERGIES AND LINKAGE.  Relative to the reference microstate (all His HIE, all acids charged):
        g_i(HID; pH) = dE_i(HID)
        g_i(HIP; pH) = RT ln10 (pH - pKa_int,i)         [prot./deprot. free energy of the His]
        g_i(ASH/GLH; pH) = RT ln10 (pH - pKa_int,i)
        G(s; pH) = sum_i g_i(s_i; pH) + sum_{i<j} W_ij(s_i, s_j)
        Z(pH) = sum_s exp(-G(s; pH)/RT)                 [exhaustive enumeration over all microstates]
        dG_bind(pH) = -RT ln[ Z_complex / (Z_binder Z_target) ] + const      (const is pH-independent and cancels)
        ddG = dG_bind(6.0) - dG_bind(7.4)
   In the independent-site limit (W_ij := 0) this reduces ANALYTICALLY to the project's P formula
   (apbs_linkage.linkage_term with pKa_bound = pKa_int in the complex and pKa_free = pKa_int in the free partner); that identity is
   verified numerically (validation test `independent_limit_equals_P_formula`).  `ddG_independent` in the output is exactly that
   limit computed from the SAME energies, so ddG_coupled - ddG_independent is the effect of the site-site coupling alone.

=====================================================================================================================================
LIMITATIONS (read before using any number)
=====================================================================================================================================
  * rigid heavy atoms; only hydrogens move.  No side-chain or backbone response to protonation.
  * one common atomic model: a 'missing' proton keeps its GB volume and only loses its charge.
  * GBn2 + a uniform solute dielectric is not a Poisson-Boltzmann calculation with a molecular dielectric boundary.
  * no explicit water, no ions beyond Debye-Hueckel screening, no pH-dependent conformational ensemble, no His ring flips.
  * NOT calibrated: there is no experimental pH-dependence set for this system, and the project's control set
    (reports/ph_scoring_notes.md section 4) was never run through this estimator.
  * Lys/Arg/Tyr/Cys/termini are fixed charges; if PROPKA says one of them would change state in 6.0-7.4 it is only flagged.

usage (driver in environment/venv_analysis; the OpenMM stage re-execs itself inside the module environment)
  ph_microstates_gb.py sites    --cif C.cif --out SITES.json [--binder Z --targets A,B,C --max-sites 14]
  ph_microstates_gb.py energies --pdb S.pdb --sites SITES.json --out E.json [--platform CPU --threads 4]   (module env; called by 'run')
  ph_microstates_gb.py run      --cif C.cif --sites SITES.json --system complex|binder|target --out E.json [...]
  ph_microstates_gb.py analyze  --complex Ec.json --binder Eb.json --target Et.json --out-prefix PFX [--eps-in 4]
  ph_microstates_gb.py selftest --out work/quality/v3/D3/selftest.json                                     (validation tests)
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_ENV = "AlphaFold/2.3.2-foss-2022b-CUDA-12.1.1"          # same OpenMM 8.0 install as scripts/quality/relax_restrained.py
VENV_PY = f"{PROJ}/environment/venv_analysis/bin/python"
D3 = f"{PROJ}/work/quality/v3/D3"

R_KCAL = 0.0019872041
TEMP = 298.15
RT = R_KCAL * TEMP                      # 0.59248 kcal/mol
LN10 = math.log(10.0)
KJ2KCAL = 1.0 / 4.184
EPS_SOLVENT = 78.5
SALT_M = 0.15
PH_REF, PH_LOW = 7.4, 6.0
EPS_IN_MAIN, EPS_IN_SENS = 4.0, (2.0, 8.0)
PKA_MODEL = {"HIS": 6.5, "ASP": 3.9, "GLU": 4.3}                # model values USED (task D3); not fitted, not validated here
STATES = {"HIS": ("HIE", "HID", "HIP"), "ASP": ("ASP", "ASH"), "GLU": ("GLU", "GLH")}
NPROT = {"HIE": 0, "HID": 0, "HIP": 1, "ASP": 0, "ASH": 1, "GLU": 0, "GLH": 1}
FULLY_PROT = {"HIS": "HIP", "ASP": "ASH", "GLU": "GLH"}
REF_STATE = {"HIS": "HIE", "ASP": "ASP", "GLU": "GLU"}
SIDECHAIN_SKIP = {"N", "CA", "C", "O", "OXT", "H", "H1", "H2", "H3", "HA", "HA2", "HA3"}
NT_GROUP = ("N", "H1", "H2", "H3")
CT_GROUP = ("C", "O", "OXT")
METHOD_VERSION = "ph_microstates_gb_v1"


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ===================================================================================================== site selection (gemmi, venv)
def load_heavy(cif):
    import gemmi
    import numpy as np
    st = gemmi.read_structure(cif)
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    rows = []
    for ch in st[0]:
        resl = [r for r in ch if r.find_atom("CA", "*") is not None and r.het_flag != "H"]
        first, last = (resl[0].seqid.num, resl[-1].seqid.num) if resl else (None, None)
        for r in resl:
            for a in r:
                if a.element.name.upper() in ("H", "D"):
                    continue
                rows.append(dict(chain=ch.name, resnum=r.seqid.num, resname=r.name, atom=a.name,
                                 xyz=np.array([a.pos.x, a.pos.y, a.pos.z]), terminal=(r.seqid.num in (first, last))))
    return rows


def select_sites(cif, binder="Z", targets=("A", "B", "C"), max_sites=14, his_cut=12.0, acid_cut=8.0):
    import numpy as np
    from scipy.spatial import cKDTree
    atoms = load_heavy(cif)
    X = np.array([a["xyz"] for a in atoms])
    isb = np.array([a["chain"] == binder for a in atoms])
    ist = np.array([a["chain"] in targets for a in atoms])
    tb, tt = cKDTree(X[isb]), cKDTree(X[ist])
    byres = {}
    for i, a in enumerate(atoms):
        byres.setdefault((a["chain"], a["resnum"]), dict(resname=a["resname"], terminal=a["terminal"], idx=[]))["idx"].append(i)
    cand = []
    for key, r in byres.items():
        if r["resname"] not in ("HIS", "ASP", "GLU"):
            continue
        sc = [i for i in r["idx"] if atoms[i]["atom"] not in SIDECHAIN_SKIP]
        if not sc:
            continue
        side = "binder" if key[0] == binder else "target"
        d_partner = float((tt if side == "binder" else tb).query(X[sc])[0].min())
        cand.append(dict(chain=key[0], resnum=key[1], resname=r["resname"], side=side, terminal=bool(r["terminal"]),
                         sc_idx=sc, d_partner_A=round(d_partner, 3)))
    his = [c for c in cand if c["resname"] == "HIS" and c["d_partner_A"] <= his_cut]
    his_xyz = np.array([X[c["sc_idx"]] for c in his], dtype=object) if his else None
    keep, dropped = [], []
    for c in cand:
        if c["resname"] == "HIS":
            ok = c["d_partner_A"] <= his_cut
            why = f"His d_partner {c['d_partner_A']} A > {his_cut}" if not ok else ""
        else:
            d_his = 99.0
            for h in his:
                d_his = min(d_his, float(np.linalg.norm(X[c["sc_idx"]][:, None, :] - X[h["sc_idx"]][None, :, :], axis=2).min()))
            c["d_nearest_selected_his_A"] = round(d_his, 3)
            ok = (c["d_partner_A"] <= acid_cut) or (d_his <= acid_cut)
            why = f"acid d_partner {c['d_partner_A']} A and d_His {round(d_his,3)} A both > {acid_cut}" if not ok else ""
        if not ok:
            continue
        if c["terminal"]:
            dropped.append(dict(**{k: c[k] for k in ("chain", "resnum", "resname", "side", "d_partner_A")},
                                reason="chain-terminal residue (Amber terminal template != in-chain template)"))
            continue
        keep.append(c)
    keep.sort(key=lambda c: (c["d_partner_A"], c["chain"], c["resnum"]))
    if len(keep) > max_sites:
        for c in keep[max_sites:]:
            dropped.append(dict(**{k: c[k] for k in ("chain", "resnum", "resname", "side", "d_partner_A")},
                                reason=f"ranked beyond --max-sites {max_sites} by distance to the partner"))
        keep = keep[:max_sites]
    sites = []
    for c in keep:
        sites.append(dict(chain=c["chain"], resnum=c["resnum"], resname=c["resname"], side=c["side"],
                          d_partner_A=c["d_partner_A"], d_nearest_selected_his_A=c.get("d_nearest_selected_his_A"),
                          states=list(STATES[c["resname"]]), ref_state=REF_STATE[c["resname"]],
                          label=("H" if c["resname"] == "HIS" else "D" if c["resname"] == "ASP" else "E") + f"{c['resnum']}{c['chain']}"))
    return dict(cif=os.path.relpath(cif, PROJ), cif_sha256=sha256(cif), binder=binder, targets=list(targets), utc=utc(),
                selection=dict(his_cut_A=his_cut, acid_cut_A=acid_cut, max_sites=max_sites,
                               rule="His within his_cut of the partner; Asp/Glu within acid_cut of the partner or of a selected His; "
                                    "chain-terminal residues excluded; ranked by distance to the partner"),
                n_sites=len(sites), sites=sites, dropped=dropped, method_version=METHOD_VERSION)


# ===================================================================================================== ff14SB template charges (venv or module env)
def ff_charges():
    """{residue_template: {atom_name: charge}} from the amber14 ff14SB XML that amber14-all.xml loads (sha256 recorded)."""
    import xml.etree.ElementTree as ET
    try:
        import openmm.app as app
        data = os.path.join(os.path.dirname(app.__file__), "data")
    except Exception:
        data = os.environ["TNF_OPENMM_DATA"]
    p = os.path.join(data, "amber14/protein.ff14SB.xml")
    root = ET.parse(p).getroot()
    out = {}
    for r in root.find("Residues").findall("Residue"):
        out[r.get("name")] = {a.get("name"): float(a.get("charge")) for a in r.findall("Atom")}
    return out, dict(path=p, sha256=sha256(p))


# ===================================================================================================== OpenMM engine (module env only)
def _pdb_line(serial, name, resname, chain, resnum, xyz, element):
    nm = f"{name:>4}" if len(name) >= 4 else f" {name:<3}"
    return (f"ATOM  {serial:5d} {nm} {resname:>3} {chain}{resnum:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          "
            f"{element:>2}")


def write_subsystem_pdb(cif, chains, out_pdb):
    """heavy-atom PDB of the requested chains (same convention as relax_restrained.prep_pdb); returns backbone breaks."""
    import gemmi
    st = gemmi.read_structure(cif)
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    m = st[0]
    lines, serial, breaks, nres = [], 0, [], {}
    for cname in chains:
        ch = next((c for c in m if c.name == cname), None)
        if ch is None:
            raise ValueError(f"chain {cname} not in {cif}")
        prev_c, prev_num, n = None, None, 0
        for r in ch:
            if r.het_flag == "H" or r.find_atom("CA", "*") is None:
                continue
            n += 1
            na = r.find_atom("N", "*")
            if prev_c is not None and na is not None and prev_c.dist(na.pos) > 1.8:
                breaks.append((cname, prev_num, r.seqid.num, round(prev_c.dist(na.pos), 3)))
            for a in r:
                el = a.element.name.upper()
                if el in ("H", "D"):
                    continue
                serial += 1
                lines.append(_pdb_line(serial, a.name, r.name, cname, r.seqid.num, (a.pos.x, a.pos.y, a.pos.z), el))
            ca = r.find_atom("C", "*")
            prev_c = ca.pos if ca is not None else None
            prev_num = r.seqid.num
        nres[cname] = n
        lines.append("TER")
    lines.append("END")
    open(out_pdb, "w").write("\n".join(lines) + "\n")
    return dict(chains=nres, breaks=breaks, n_atoms=serial)


def write_model_compound_pdb(cif, chain, resnum, out_pdb):
    """residue `resnum` of `chain` with ACE / NME caps built from the flanking residues' own coordinates."""
    import gemmi
    st = gemmi.read_structure(cif)
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    ch = next(c for c in st[0] if c.name == chain)
    resl = [r for r in ch if r.find_atom("CA", "*") is not None and r.het_flag != "H"]
    k = next(i for i, r in enumerate(resl) if r.seqid.num == resnum)
    if k == 0 or k == len(resl) - 1:
        raise ValueError("model compound needs both flanking residues")
    prev, cur, nxt = resl[k - 1], resl[k], resl[k + 1]
    lines, serial = [], 0

    def add(name, resname, num, pos, el):
        nonlocal serial
        serial += 1
        lines.append(_pdb_line(serial, name, resname, chain, num, (pos.x, pos.y, pos.z), el))
    # ACE: CH3 (from prev CA), C, O
    for src, name, el in (("CA", "CH3", "C"), ("C", "C", "C"), ("O", "O", "O")):
        a = prev.find_atom(src, "*")
        if a is None:
            raise ValueError(f"ACE cap: {src} missing in {chain}{prev.seqid.num}")
        add(name, "ACE", resnum - 1, a.pos, el)
    for a in cur:
        el = a.element.name.upper()
        if el in ("H", "D") or a.name == "OXT":
            continue
        add(a.name, cur.name, resnum, a.pos, el)
    lines.append("TER")                                     # no TER inside: ACE-res-NME is one chain; TER after
    lines.pop()                                             # (keep it one chain)
    # NME: N (from next N), CH3 (from next CA)
    for src, name, el in (("N", "N", "N"), ("CA", "CH3", "C")):
        a = nxt.find_atom(src, "*")
        if a is None:
            raise ValueError(f"NME cap: {src} missing in {chain}{nxt.seqid.num}")
        add(name, "NME", resnum + 1, a.pos, el)
    lines += ["TER", "END"]
    open(out_pdb, "w").write("\n".join(lines) + "\n")
    return dict(n_atoms=serial, resname=cur.name)


def make_gb(top, system, soluteDielectric, kappa_nm, cutoff_nm):
    """GBn2 (Amber igb=8) built directly from openmm.app.internal.customgbforces so that the salt screening (kappa) and the solute
    dielectric can be set explicitly - the implicit/gbn2.xml route of ForceField has no salt parameter in OpenMM 8.0."""
    import openmm as mm
    from openmm import app, unit
    from openmm.app.internal import customgbforces as cgb
    f = cgb.GBSAGBn2Force(solventDielectric=EPS_SOLVENT, soluteDielectric=soluteDielectric, SA="ACE",
                          cutoff=cutoff_nm, kappa=kappa_nm)
    params = f.getStandardParameters(top)
    nb = [x for x in system.getForces() if isinstance(x, mm.NonbondedForce)][0]
    q = [nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(nb.getNumParticles())]
    f.addParticles([[q[i]] + list(params[i]) for i in range(len(q))])
    f.finalize()
    f.setNonbondedMethod(mm.CustomGBForce.CutoffNonPeriodic)
    f.setCutoffDistance(cutoff_nm * unit.nanometer)
    return f


def kappa_from_salt(salt_M):
    """OpenMM's own conversion (openmm/app/amberprmtopfile.py:267): kappa [1/nm] = 50.33355*sqrt(c/eps/T)*7.3 (0.73 ion-exclusion factor)."""
    return 50.33355 * math.sqrt(salt_M / EPS_SOLVENT / TEMP) * 7.3


def build_context(pdb_path, site_specs, breaks=(), platform="CPU", threads=4, salt=SALT_M, h_iter=600, termini="charged",
                  cutoff_nm=2.0, eps_check=0.0):
    """Common atomic model (every site fully protonated) with hydrogens minimised at fixed heavy atoms, then an energy-only context
    whose force groups are  0 = NonbondedForce (vacuum Coulomb + LJ, reaction-field dielectric set to 1),
    1 = GBn2 with eps_in = 1, 2 = GBn2 with eps_in = 2, 3 = everything else.  Because the GBn2 polarisation energy is exactly
    E_GB(eps_in) = S/eps_in + K/eps_solvent with S and K independent of eps_in, the two GB groups give S and K exactly, so the energy
    at ANY solute dielectric follows analytically from one evaluation (see eps_combine)."""
    import numpy as np
    import openmm as mm
    from openmm import app, unit
    from pdbfixer import PDBFixer
    sys.path.insert(0, HERE)
    import relax_restrained as rr                                   # zero_bonded_terms_across_breaks (imported, not modified)
    t0 = time.time()
    fixer = PDBFixer(filename=pdb_path)
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.nonstandardResidues = []
    fixer.findMissingAtoms()
    n_add = sum(len(v) for v in fixer.missingAtoms.values()) + sum(len(v) for v in fixer.missingTerminals.values())
    fixer.addMissingAtoms()
    modeller = app.Modeller(fixer.topology, fixer.positions)
    ff = app.ForceField("amber14-all.xml")
    want = {(s["chain"], int(s["resnum"])): FULLY_PROT[s["resname"]] for s in site_specs}
    variants, used = [], {}
    for res in modeller.topology.residues():
        key = (res.chain.id, int(res.id))
        v = want.get(key)
        if v is not None:
            variants.append(v)
            used[f"{key[0]}{key[1]}"] = v
        else:
            variants.append({"ASP": "ASP", "GLU": "GLU", "HIS": "HIE", "LYS": "LYS", "ASH": "ASP", "GLH": "GLU", "HID": "HIE",
                             "HIP": "HIE", "LYN": "LYS"}.get(res.name))
    modeller.addHydrogens(ff, pH=7.0, variants=variants)
    top, pos = modeller.topology, modeller.positions
    kappa = kappa_from_salt(salt)

    def fresh_system(gb_eps_list):
        sysm = ff.createSystem(top, nonbondedMethod=app.CutoffNonPeriodic, nonbondedCutoff=cutoff_nm * unit.nanometer,
                               constraints=None, rigidWater=False)
        nbf = [f for f in sysm.getForces() if isinstance(f, mm.NonbondedForce)][0]
        nbf.setReactionFieldDielectric(1.0)         # all solvent screening comes from GB, none from a reaction field
        gbl = [make_gb(top, sysm, e, kappa, cutoff_nm) for e in gb_eps_list]
        for g in gbl:
            sysm.addForce(g)
        nbroken = rr.zero_bonded_terms_across_breaks(sysm, top, breaks) if breaks else dict(bonds=0, angles=0, torsions=0)
        return sysm, nbf, gbl, nbroken

    # --- stage 1: hydrogen-only minimisation (single GB, eps_in = 1), all heavy atoms restrained at 1000 kcal/mol/A^2
    sys1, nb1, gb1, nbroken = fresh_system([1.0])
    pos_nm = np.array(pos.value_in_unit(unit.nanometer))
    heavy = [a.index for a in top.atoms() if a.element is not None and a.element.symbol != "H"]
    f_all = mm.CustomExternalForce("0.5*k_all*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    f_all.addGlobalParameter("k_all", 1000.0 * 4.184 * 100.0)
    for p in ("x0", "y0", "z0"):
        f_all.addPerParticleParameter(p)
    for i in heavy:
        f_all.addParticle(i, [float(v) for v in pos_nm[i]])
    sys1.addForce(f_all)
    integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    plat = mm.Platform.getPlatformByName(platform)
    props = {"Threads": str(threads)} if platform == "CPU" else ({"Precision": "mixed"} if platform == "CUDA" else {})
    sim1 = app.Simulation(top, sys1, integ, plat, props)
    sim1.context.setPositions(pos)
    e0 = sim1.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    sim1.minimizeEnergy(tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=h_iter)
    e1 = sim1.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    minpos = sim1.context.getState(getPositions=True).getPositions()
    fin = np.array(minpos.value_in_unit(unit.nanometer))
    d = np.linalg.norm(fin - pos_nm, axis=1) * 10.0
    del sim1
    # --- stage 2: energy-only context with two GB forces (eps_in 1 and 2) in separate force groups
    eps_list = [1.0, 2.0] + ([float(eps_check)] if eps_check else [])
    sys2, nb, gbl, _ = fresh_system(eps_list)
    for f in sys2.getForces():
        f.setForceGroup(3)
    nb.setForceGroup(0)
    gbl[0].setForceGroup(1)
    gbl[1].setForceGroup(2)
    if len(gbl) > 2:
        gbl[2].setForceGroup(4)
    integ2 = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    sim = app.Simulation(top, sys2, integ2, plat, props)
    sim.context.setPositions(minpos)
    idx = {}
    for res in top.residues():
        idx[(res.chain.id, int(res.id))] = {a.name: a.index for a in res.atoms()}
    base_q = [nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(nb.getNumParticles())]
    info = dict(openmm=mm.__version__, pdb=pdb_path, n_atoms=top.getNumAtoms(), n_residues=top.getNumResidues(),
                pdbfixer_heavy_atoms_added=int(n_add), variants_used=used, E_before_H_min_kJ=round(e0, 2),
                E_after_H_min_kJ=round(e1, 2), max_heavy_displacement_A=round(float(d[heavy].max()), 4),
                rms_all_displacement_A=round(float(np.sqrt((d ** 2).mean())), 4),
                bonded_terms_switched_off_at_breaks=nbroken, breaks=[list(b) for b in breaks], gb_force="GBSAGBn2Force (Amber igb=8)",
                salt_M=salt, kappa_per_nm=round(kappa, 5), solvent_dielectric=EPS_SOLVENT, gb_eps_in_groups=[1.0, 2.0],
                nonbonded_cutoff_nm=cutoff_nm, reaction_field_dielectric=1.0, eps_check=float(eps_check), sa_term="ACE (charge-independent, cancels in all differences)",
                h_min_iterations=h_iter, seconds_build=round(time.time() - t0, 1),
                platform=sim.context.getPlatform().getName(), termini_variant=termini)
    return sim, nb, gbl, idx, base_q, info


class Evaluator:
    """single-point (E_nb, E_gb[eps_in=1], E_gb[eps_in=2]) in kcal/mol for arbitrary charge vectors on a fixed atomic model."""

    def __init__(self, sim, nb, gbl, idx, base_q, charges, sites, termini="charged", top=None):
        from openmm import unit
        self.sim, self.nb, self.gbl, self.idx = sim, nb, gbl, idx
        self.unit = unit
        self.q = list(base_q)
        self.gb_other = []
        for gb in gbl:
            self.gb_other.append({i: [float(x) for x in list(gb.getParticleParameters(i))[1:]] for i in range(gb.getNumParticles())})
        self.charges = charges
        self.sites = sites
        self.touched = set()
        self.n_eval = 0
        self.seconds = 0.0
        self.termini_zeroed = []
        if termini == "neutralised":
            self._neutralise_termini(top)
        self._apply_all()

    def _neutralise_termini(self, top):
        groups = {}
        for ch in top.chains():
            rs = list(ch.residues())
            if not rs:
                continue
            groups.setdefault((ch.id, int(rs[0].id)), set()).update(NT_GROUP)
            groups.setdefault((ch.id, int(rs[-1].id)), set()).update(CT_GROUP)
        for key, names in groups.items():
            for nm in names:
                i = self.idx.get(key, {}).get(nm)
                if i is not None:
                    self.q[i] = 0.0
                    self.touched.add(i)
                    self.termini_zeroed.append(f"{key[0]}{key[1]}:{nm}")

    def _set_site(self, site, state):
        key = (site["chain"], int(site["resnum"]))
        tmpl = self.charges[state]
        for nm, i in self.idx[key].items():
            self.q[i] = tmpl.get(nm, 0.0)
            self.touched.add(i)

    def _apply_all(self):
        for s in self.sites:
            self._set_site(s, s["ref_state"])
        self._push(force_all=True)

    def _push(self, force_all=False):
        ids = range(self.nb.getNumParticles()) if force_all else sorted(self.touched)
        for i in ids:
            p = self.nb.getParticleParameters(i)
            self.nb.setParticleParameters(i, self.q[i], p[1], p[2])
            for k, gb in enumerate(self.gbl):
                gb.setParticleParameters(i, [self.q[i]] + self.gb_other[k][i])
        self.nb.updateParametersInContext(self.sim.context)
        for gb in self.gbl:
            gb.updateParametersInContext(self.sim.context)
        self.touched = set()

    def energy(self, assignment):
        """assignment: {site_index: state}; sites not listed stay at their reference state."""
        t0 = time.time()
        for k, s in enumerate(self.sites):
            self._set_site(s, assignment.get(k, s["ref_state"]))
        self._push()
        out = []
        for g in ((0, 1, 2, 4) if len(self.gbl) > 2 else (0, 1, 2)):
            e = self.sim.context.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(self.unit.kilojoule_per_mole)
            out.append(e * KJ2KCAL)
        self.n_eval += 1
        self.seconds += time.time() - t0
        return tuple(out)


def site_terms(ev, sites, want_three_body=True):
    """reference, single-site and pair energies (E_coulomb, E_GB) in kcal/mol."""
    out = dict(ref=ev.energy({}), singles={}, pairs={})
    for i, s in enumerate(sites):
        for st in s["states"]:
            if st == s["ref_state"]:
                continue
            out["singles"][f"{i}|{st}"] = ev.energy({i: st})
    for i in range(len(sites)):
        for j in range(i + 1, len(sites)):
            for si in sites[i]["states"]:
                if si == sites[i]["ref_state"]:
                    continue
                for sj in sites[j]["states"]:
                    if sj == sites[j]["ref_state"]:
                        continue
                    out["pairs"][f"{i}|{si}|{j}|{sj}"] = ev.energy({i: si, j: sj})
    if want_three_body and len(sites) >= 3:
        tb = []
        for (i, j, k) in list(itertools.combinations(range(len(sites)), 3))[:3]:
            a = {i: [x for x in sites[i]["states"] if x != sites[i]["ref_state"]][0],
                 j: [x for x in sites[j]["states"] if x != sites[j]["ref_state"]][0],
                 k: [x for x in sites[k]["states"] if x != sites[k]["ref_state"]][0]}
            tb.append(dict(sites=[i, j, k], states=[a[i], a[j], a[k]], energy=ev.energy(a)))
        out["three_body_probe"] = tb
    return out


def cmd_energies(a):
    """OpenMM stage - must run inside the module environment."""
    spec = json.load(open(a.sites))
    sites = spec["sites_this_system"]
    charges, ffinfo = ff_charges()
    need = set()
    for s in sites:
        need |= set(s["states"])
    missing = [n for n in need if n not in charges]
    if missing:
        raise RuntimeError(f"ff14SB templates missing: {missing}")
    for n in sorted(need):
        qs = sum(charges[n].values())
        exp = {"HIP": 1.0, "ASP": -1.0, "GLU": -1.0}.get(n, 0.0)
        if abs(qs - exp) > 1e-6:
            raise RuntimeError(f"template {n} net charge {qs} != {exp}")
    resume = None
    if os.path.exists(a.out):
        try:
            old = json.load(open(a.out))
            if old.get("pdb_sha256") == sha256(a.pdb) and old.get("terms", {}).get("pairs") and old.get("method_version") == METHOD_VERSION:
                resume = old
        except Exception:
            resume = None
    if resume is not None and not a.eps_check:
        terms = resume["terms"]
        info = resume["build"]
        ev = None
        print(json.dumps(dict(resumed_terms_from=os.path.basename(a.out), n_eval=resume.get("n_energy_evaluations"))))
    else:
        sim, nb, gbl, idx, base_q, info = build_context(a.pdb, sites, spec.get("breaks", ()), a.platform, a.threads, a.salt,
                                                        a.h_iter, a.termini, a.cutoff_nm, a.eps_check)
        ev = Evaluator(sim, nb, gbl, idx, base_q, charges, sites, a.termini, sim.topology)
        terms = site_terms(ev, sites, want_three_body=not a.no_three_body)
    out = dict(system=spec.get("system"), pdb=os.path.relpath(a.pdb, PROJ) if a.pdb.startswith(PROJ) else a.pdb,
               pdb_sha256=sha256(a.pdb), source_cif=spec.get("source_cif"), source_cif_sha256=spec.get("source_cif_sha256"),
               sites=sites, terms=terms, build=info, ff=ffinfo, method_version=METHOD_VERSION,
               n_energy_evaluations=(ev.n_eval if ev is not None else resume.get("n_energy_evaluations")),
               seconds_energies=(round(ev.seconds, 1) if ev is not None else resume.get("seconds_energies")),
               termini_variant=a.termini, termini_zeroed=(getattr(ev, "termini_zeroed", []) if ev is not None else resume.get("termini_zeroed", [])),
               resumed_terms=bool(resume is not None and ev is None), utc=utc())
    # model compounds (same procedure, same coordinates, capped single residue)
    mc = {}
    for i, s in enumerate(sites):
        p = s.get("model_compound_pdb")
        if not p or not os.path.exists(p):
            mc[str(i)] = dict(error=s.get("model_compound_error", f"model compound PDB missing: {p}"))
            continue
        one = [dict(s)]
        sim2, nb2, gbl2, idx2, bq2, inf2 = build_context(p, one, (), a.platform, min(2, a.threads), a.salt, a.h_iter,
                                                        "charged", a.cutoff_nm)
        ev2 = Evaluator(sim2, nb2, gbl2, idx2, bq2, charges, one, "charged", sim2.topology)
        t2 = site_terms(ev2, one, want_three_body=False)
        mc[str(i)] = dict(label=s["label"], pdb=p, terms=t2,
                          max_heavy_displacement_A=inf2["max_heavy_displacement_A"], seconds=round(ev2.seconds, 2))
        del sim2
    out["model_compounds"] = mc
    if a.mc_selftest:
        # INDEPENDENT second build of every model compound: the pKa_int of a model compound treated as its own 'protein' must be
        # exactly pKa_model, and the two builds must agree (determinism of build + hydrogen minimisation + energy evaluation).
        st = {}
        for i, s0 in enumerate(sites):
            m = mc.get(str(i), {})
            if "terms" not in m:
                continue
            p2 = m["pdb"]
            one = [dict(s0)]
            sim3, nb3, gbl3, idx3, bq3, inf3 = build_context(p2, one, (), a.platform, min(2, a.threads), a.salt, a.h_iter, "charged",
                                                             a.cutoff_nm)
            ev3 = Evaluator(sim3, nb3, gbl3, idx3, bq3, charges, one, "charged", sim3.topology)
            t3 = site_terms(ev3, one, want_three_body=False)
            del sim3
            prot = FULLY_PROT[s0["resname"]]
            d2, _ = decode(m["terms"], one, EPS_IN_MAIN)
            d3, _ = decode(t3, one, EPS_IN_MAIN)
            st[s0["label"]] = dict(pka_model=PKA_MODEL[s0["resname"]],
                                   pka_int_selfsystem=pka_int(d3[0][prot], d2[0][prot], s0["resname"]),
                                   dE_prot_build1=d2[0][prot], dE_prot_build2=d3[0][prot],
                                   abs_build_difference_kcal=abs(d3[0][prot] - d2[0][prot]))
        json.dump(st, open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "mc_selftest_" + os.path.basename(a.out)), "w"), indent=1)
    if a.eps_check:
        ref = terms["ref"]
        chk = []
        for key, e in terms["singles"].items():
            d = [e[k] - ref[k] for k in range(3)]
            analytic = eps_combine(d, a.eps_check)
            direct = (e[0] - ref[0]) / a.eps_check + (e[3] - ref[3])
            chk.append(dict(key=key, analytic_kcal=analytic, direct_kcal=direct, abs_diff=abs(analytic - direct)))
        out["eps_check"] = dict(eps_in=a.eps_check, n=len(chk), max_abs_diff_kcal=max(c["abs_diff"] for c in chk) if chk else None,
                                note="analytic = dE_coul/eps + S/eps + K from the eps_in=1 and 2 groups; direct = dE_coul/eps + dE_GB "
                                     "from a GBn2 force built at eps_in itself", rows=chk)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(dict(system=out["system"], n_sites=len(sites), n_eval=out["n_energy_evaluations"],
                          seconds=out["seconds_energies"], build_s=info["seconds_build"],
                          max_heavy_disp_A=info["max_heavy_displacement_A"], n_model_compounds=len(mc))))


# ===================================================================================================== driver (venv) -> module env
def run_in_module_env(args_list):
    cmd = (f"if ! type module >/dev/null 2>&1; then source /etc/profile.d/z01_lmodinit.sh 2>/dev/null; fi; "
           f"module load {MODULE_ENV} >/dev/null 2>&1 || exit 97; export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1; "
           f"python {os.path.abspath(__file__)} " + " ".join(args_list))
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def cmd_run(a):
    spec = json.load(open(a.sites))
    cif = os.path.join(PROJ, spec["cif"]) if not spec["cif"].startswith("/") else spec["cif"]
    binder, targets = spec["binder"], spec["targets"]
    if a.system == "complex":
        chains, keep = [binder] + list(targets), lambda s: True
    elif a.system == "binder":
        chains, keep = [binder], lambda s: s["side"] == "binder"
    else:
        chains, keep = list(targets), lambda s: s["side"] == "target"
    src_cif = a.cif or cif
    if a.chain_rename:
        import gemmi
        mp = dict(x.split(":") for x in a.chain_rename.split(","))
        st = gemmi.read_structure(src_cif)
        st.setup_entities()
        for ch in st[0]:
            if ch.name in mp:
                ch.name = mp[ch.name]
        st.setup_entities()
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        src_cif = os.path.join(os.path.dirname(os.path.abspath(a.out)), "renamed_" + os.path.basename(a.out).replace(".json", "") + ".cif")
        st.make_mmcif_document().write_file(src_cif)
    wd = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(wd, exist_ok=True)
    pdb = os.path.join(wd, f"{a.system}.pdb")
    prep = write_subsystem_pdb(src_cif, chains, pdb)
    sub = dict(spec)
    sub["system"] = a.system
    sub["source_cif"] = os.path.relpath(src_cif, PROJ) if src_cif.startswith(PROJ) else src_cif
    sub["source_cif_sha256"] = sha256(src_cif)
    sub["breaks"] = prep["breaks"]
    sub["sites_this_system"] = [s for s in spec["sites"] if keep(s)]
    # model-compound PDBs are built HERE (the OpenMM module environment has no gemmi)
    mcdir = os.path.join(wd, f"mc_{a.system}" + ("" if a.cif is None else "_alt"))
    os.makedirs(mcdir, exist_ok=True)
    for s2 in sub["sites_this_system"]:
        mp = os.path.join(mcdir, f"mc_{s2['label']}.pdb")
        try:
            mi = write_model_compound_pdb(src_cif, s2["chain"], int(s2["resnum"]) + (int(a.renumber_shift) if a.renumber_shift else 0), mp)
            s2["model_compound_pdb"] = mp
            s2["model_compound_resname"] = mi["resname"]
        except Exception as e:
            s2["model_compound_pdb"] = None
            s2["model_compound_error"] = f"{type(e).__name__}: {e}"
    if a.renumber_shift:
        sh = int(a.renumber_shift)
        for s in sub["sites_this_system"]:
            s["resnum"] = int(s["resnum"]) + sh
    sp = os.path.join(wd, f"{a.system}_sites.json")
    json.dump(sub, open(sp, "w"), indent=1)
    args = ["energies", "--pdb", pdb, "--sites", sp, "--out", a.out, "--platform", a.platform, "--threads", str(a.threads),
            "--salt", str(a.salt), "--h-iter", str(a.h_iter), "--termini", a.termini, "--cutoff-nm", str(a.cutoff_nm),
            "--eps-check", str(a.eps_check)]
    if a.mc_selftest:
        args.append("--mc-selftest")
    if a.no_three_body:
        args.append("--no-three-body")
    rc, so, se = run_in_module_env(args)
    print(so.strip())
    if rc != 0:
        print(se[-3000:], file=sys.stderr)
        sys.exit(rc)


# ===================================================================================================== analysis (venv)
def eps_combine(d, eps_in):
    """energy DIFFERENCE d = (dE_nb, dE_gb_eps1, dE_gb_eps2) -> difference at solute dielectric eps_in.
    E_GB(eps) = S/eps + K  with  S = 2*(E_gb1 - E_gb2),  K = 2*E_gb2 - E_gb1 (exact, see module docstring);
    the direct Coulomb difference is screened by the same eps_in (PB-like convention; eps_in = 1 = plain GB)."""
    d_nb, g1, g2 = d
    S = 2.0 * (g1 - g2)
    K = 2.0 * g2 - g1
    return d_nb / eps_in + S / eps_in + K


def decode(terms, sites, eps_in):
    """-> (dE[i][state], W[(i,j)][(si,sj)]) in kcal/mol at the requested solute dielectric."""
    ref = terms["ref"]
    dE, W = {}, {}
    for key, e in terms["singles"].items():
        i, st = key.split("|")
        dE.setdefault(int(i), {})[st] = eps_combine([e[k] - ref[k] for k in range(3)], eps_in)
    for key, e in terms["pairs"].items():
        i, si, j, sj = key.split("|")
        i, j = int(i), int(j)
        w = eps_combine([e[k] - ref[k] for k in range(3)], eps_in) - dE[i][si] - dE[j][sj]
        W.setdefault((i, j), {})[(si, sj)] = w
    for k, s in enumerate(sites):
        dE.setdefault(k, {})[s["ref_state"]] = 0.0
    return dE, W


def pka_int(dE_prot, dE_model, resname):
    return PKA_MODEL[resname] - (dE_prot - dE_model) / (RT * LN10)


def pka_eff(pkai, dE_neutral_extra):
    """EFFECTIVE (tautomer-corrected) pKa of a site whose DEPROTONATED form has more than one state.
    Z_site(pH) = A + 10^(pKa_int - pH) with A = 1 + sum over the extra neutral states of exp(-dE/RT) (the reference neutral state
    contributes 1), so Z_site/A = 1 + 10^(pKa_eff - pH) with pKa_eff = pKa_int - log10(A).  For Asp/Glu A = 1 and pKa_eff = pKa_int.
    The independent-site limit of the microstate enumeration equals the project's P formula evaluated with pKa_eff, NOT with pKa_int
    (checked numerically, validation test T9)."""
    A = 1.0 + sum(math.exp(-x / RT) for x in dE_neutral_extra)
    return pkai - math.log10(A)


def site_energies(E, eps_in):
    """per-system: dE, W, pKa_int, tautomer term, keyed by site label."""
    sites = E["sites"]
    dE, W = decode(E["terms"], sites, eps_in)
    mc = E.get("model_compounds", {})
    out = {}
    for k, s in enumerate(sites):
        prot = FULLY_PROT[s["resname"]]
        m = mc.get(str(k), {})
        if "terms" not in m:
            out[s["label"]] = dict(index=k, error=m.get("error", "no model compound"), **{x: s[x] for x in ("chain", "resnum", "resname", "side", "label")})
            continue
        dEm, _ = decode(m["terms"], [s], eps_in)
        rec = dict(index=k, chain=s["chain"], resnum=s["resnum"], resname=s["resname"], side=s["side"], label=s["label"],
                   d_partner_A=s.get("d_partner_A"), states=s["states"], ref_state=s["ref_state"],
                   dE_prot_protein=dE[k][prot], dE_prot_model=dEm[0][prot],
                   pka_int=pka_int(dE[k][prot], dEm[0][prot], s["resname"]), pka_model=PKA_MODEL[s["resname"]])
        if s["resname"] == "HIS":
            rec["dE_HID_protein"] = dE[k]["HID"]
            rec["dE_HID_model"] = dEm[0]["HID"]
            rec["pka_eff"] = pka_eff(rec["pka_int"], [dE[k]["HID"]])
        else:
            rec["pka_eff"] = rec["pka_int"]
        out[s["label"]] = rec
    return out, dE, W, sites


def lnZ_shifted(sites, dE, W, pkaint, ph, freeze=None):
    """lnZ including the absolute offset (needed because the shift differs between pH values)."""
    import numpy as np
    n = len(sites)
    stl = [[freeze[k]] if (freeze is not None and k in freeze) else list(s["states"]) for k, s in enumerate(sites)]
    combos = list(itertools.product(*stl))
    G = np.empty(len(combos))
    nprot = np.zeros(len(combos))
    for ci, c in enumerate(combos):
        g = 0.0
        for k, st in enumerate(c):
            s = sites[k]
            if st == s["ref_state"]:
                continue
            if NPROT[st] == 1:
                g += RT * LN10 * (ph - pkaint[s["label"]])
                nprot[ci] += 1
            else:
                g += dE[k][st]
        for (i, j), tab in W.items():
            si, sj = c[i], c[j]
            if si == sites[i]["ref_state"] or sj == sites[j]["ref_state"]:
                continue
            g += tab[(si, sj)]
        G[ci] = g
    m = G.min()
    w = np.exp(-(G - m) / RT)
    Z = w.sum()
    lnZ = float(np.log(Z) - m / RT)
    pops = {}
    for k, s in enumerate(sites):
        pops[s["label"]] = {st: float(w[[c[k] == st for c in combos]].sum() / Z) for st in stl[k]}
    return lnZ, pops, float((w * nprot).sum() / Z), len(combos)


def ddg_from_lnZ(lnZc, lnZb, lnZt):
    """dG_bind(pH) = -RT [lnZc - lnZb - lnZt] + const"""
    return -RT * (lnZc - lnZb - lnZt)


def apply_taut_ref(rec_map, dE, sites, taut_ref):
    """taut_ref = 'protein_absolute' : g(HID) = dE(HID, protein)  (what the module computes directly; see the report - this value is
                                      dominated by the fact that the ONE hydrogen geometry was optimised in the HIP state, and it is
                                      ~+3.4..+4.5 kcal/mol in the model compound as well, i.e. mostly an artefact)
       taut_ref = 'model_subtracted': g(HID) = dE(HID, protein) - dE(HID, model compound), i.e. only the protein-specific part, which
                                      assumes the TRUE model-compound HID/HIE free-energy difference is 0.  Both are reported."""
    if taut_ref == "protein_absolute":
        return dE, {k: v.get("pka_eff") for k, v in rec_map.items()}
    dE2 = {k: dict(v) for k, v in dE.items()}
    pke = {}
    for k, s0 in enumerate(sites):
        rec = rec_map.get(s0["label"], {})
        if s0["resname"] == "HIS" and "dE_HID_model" in rec:
            dE2[k]["HID"] = rec["dE_HID_protein"] - rec["dE_HID_model"]
            pke[s0["label"]] = pka_eff(rec["pka_int"], [dE2[k]["HID"]]) if rec.get("pka_int") is not None else None
        else:
            pke[s0["label"]] = rec.get("pka_eff")
    for lab in rec_map:
        pke.setdefault(lab, rec_map[lab].get("pka_eff"))
    return dE2, pke


def analyse(Ec, Eb, Et, eps_in=EPS_IN_MAIN, coupled=True, taut_ref="protein_absolute"):
    sc, dEc, Wc, sitesc = site_energies(Ec, eps_in)
    sb, dEb, Wb, sitesb = site_energies(Eb, eps_in)
    st_, dEt, Wt, sitest = site_energies(Et, eps_in)
    dEc, pke_c_adj = apply_taut_ref(sc, dEc, sitesc, taut_ref)
    dEb, pke_b_adj = apply_taut_ref(sb, dEb, sitesb, taut_ref)
    dEt, pke_t_adj = apply_taut_ref(st_, dEt, sitest, taut_ref)
    pk_c = {k: v.get("pka_int") for k, v in sc.items()}
    pk_b = {k: v.get("pka_int") for k, v in sb.items()}
    pk_t = {k: v.get("pka_int") for k, v in st_.items()}
    pk_free = dict(pk_b)
    pk_free.update(pk_t)
    pke_c = dict(pke_c_adj)
    pke_free = dict(pke_b_adj)
    pke_free.update(pke_t_adj)
    # a site without a usable pKa_int (missing/failed model compound, or absent from the chosen free-state structure) is DROPPED from
    # all three systems so that the cycle stays consistent; it is listed in missing_pka and must be reported.
    bad = sorted({k for k, v in pk_c.items() if v is None} | {k for k in pk_c if pk_free.get(k) is None})
    if bad:
        def prune(sl, dEx, Wx):
            keep = [k for k, s0 in enumerate(sl) if s0["label"] not in bad]
            remap = {old_i: new_i for new_i, old_i in enumerate(keep)}
            sl2 = [sl[k] for k in keep]
            dE2 = {remap[k]: v for k, v in dEx.items() if k in remap}
            W2 = {(remap[i], remap[j]): v for (i, j), v in Wx.items() if i in remap and j in remap}
            return sl2, dE2, W2
        sitesc, dEc, Wc = prune(sitesc, dEc, Wc)
        sitesb, dEb, Wb = prune(sitesb, dEb, Wb)
        sitest, dEt, Wt = prune(sitest, dEt, Wt)
    W_use = (Wc, Wb, Wt) if coupled else ({}, {}, {})
    res = {}
    for ph in (PH_REF, PH_LOW):
        lc, pc, npc, nmc = lnZ_shifted(sitesc, dEc, W_use[0], pk_c, ph)
        lb, pb, npb, nmb = lnZ_shifted(sitesb, dEb, W_use[1], pk_b, ph)
        lt, pt, npt, nmt = lnZ_shifted(sitest, dEt, W_use[2], pk_t, ph)
        res[ph] = dict(lnZ_complex=lc, lnZ_binder=lb, lnZ_target=lt, dG_bind=ddg_from_lnZ(lc, lb, lt),
                       pops_complex=pc, pops_binder=pb, pops_target=pt,
                       n_protons=dict(complex=npc, binder=npb, target=npt), n_microstates=dict(complex=nmc, binder=nmb, target=nmt))
    ddg = res[PH_LOW]["dG_bind"] - res[PH_REF]["dG_bind"]
    # per-site independent-site term (exact P-type formula from the SAME pKa_int)
    per_site = {}
    per_site_int = {}
    for lab in sc:
        if pke_c.get(lab) is None or pke_free.get(lab) is None:
            per_site[lab] = None
            per_site_int[lab] = None
            continue
        per_site[lab] = linkage(pke_c[lab], pke_free[lab])            # exact independent-site term (tautomer-corrected pKa)
        per_site_int[lab] = linkage(pk_c[lab], pk_free[lab])          # same formula with the raw pKa_int (for comparison only)
    return dict(eps_in=eps_in, coupled=coupled, taut_ref=taut_ref, ddG=ddg, by_ph=res, sites_complex=sc, sites_binder=sb, sites_target=st_,
                pka_int_complex=pk_c, pka_int_free=pk_free, pka_eff_complex=pke_c, pka_eff_free=pke_free,
                per_site_independent=per_site, per_site_independent_from_pka_int=per_site_int, missing_pka=bad)


def linkage(pka_c, pka_f, ph_ref=PH_REF, ph_low=PH_LOW):
    def lr(ph):
        return math.log10((1 + 10 ** (pka_c - ph)) / (1 + 10 ** (pka_f - ph)))
    return -RT * LN10 * (lr(ph_low) - lr(ph_ref))


def cmd_analyze(a):
    Ec, Eb, Et = (json.load(open(p)) for p in (a.complex, a.binder, a.target))
    out = dict(utc=utc(), method_version=METHOD_VERSION, inputs=dict(complex=a.complex, binder=a.binder, target=a.target),
               complex_sha256=Ec.get("pdb_sha256"), termini_variant=Ec.get("termini_variant"))
    for eps in sorted({a.eps_in} | set(EPS_IN_SENS) | {1.0}):
        cp = analyse(Ec, Eb, Et, eps, coupled=True)
        ind = analyse(Ec, Eb, Et, eps, coupled=False)
        cp2 = analyse(Ec, Eb, Et, eps, coupled=True, taut_ref="model_subtracted")
        ind2 = analyse(Ec, Eb, Et, eps, coupled=False, taut_ref="model_subtracted")
        out[f"eps_{eps:g}"] = dict(coupled=cp, independent=ind, coupled_tautsub=cp2, independent_tautsub=ind2,
                                   ddG_coupled=cp["ddG"], ddG_independent=ind["ddG"],
                                   ddG_coupling_effect=cp["ddG"] - ind["ddG"],
                                   ddG_coupled_tautsub=cp2["ddG"], ddG_independent_tautsub=ind2["ddG"],
                                   ddG_coupling_effect_tautsub=cp2["ddG"] - ind2["ddG"])
    json.dump(out, open(a.out_prefix + ".json", "w"), indent=1, default=float)
    m = out[f"eps_{a.eps_in:g}"]
    print(json.dumps(dict(eps_in=a.eps_in, ddG_coupled=round(m["ddG_coupled"], 4), ddG_independent=round(m["ddG_independent"], 4),
                          coupling=round(m["ddG_coupling_effect"], 4),
                          ddG_coupled_tautsub=round(m["ddG_coupled_tautsub"], 4),
                          ddG_independent_tautsub=round(m["ddG_independent_tautsub"], 4),
                          pka_int_complex={k: (round(v, 2) if v is not None else None) for k, v in m["coupled"]["pka_int_complex"].items()},
                          pka_int_free={k: (round(v, 2) if v is not None else None) for k, v in m["coupled"]["pka_int_free"].items()})))



# ===================================================================================================== result tables (venv)
TAG2DESIGN = {"db5e51": "tnf_db5e518eb906", "53fc93": "tnf_53fc93d7102e", "6f7731": "tnf_6f7731a6dde0", "bf56a6": "tnf_bf56a638a2d7"}


def cmd_table(a):
    import glob
    import pandas as pd
    rows, srows = [], []
    for p in sorted(glob.glob(f"{a.gb_root}/*/an_*.json")):
        unit = p.split("/")[-2]
        name = os.path.basename(p)[3:-5]
        bsrc, tsrc = name.split("__")
        t = unit.split("__")
        design = TAG2DESIGN.get(t[0], t[0])
        csrc = t[1] if len(t) > 1 else ""
        prep = t[2] if len(t) > 2 else ""
        termv = t[3] if len(t) > 3 else ""
        try:
            j = json.load(open(p))
        except Exception as e:
            rows.append(dict(unit=unit, design_id=design, error=f"{type(e).__name__}: {e}"))
            continue
        for key in [k for k in j if k.startswith("eps_")]:
            eps = float(key[4:])
            blk = j[key]
            cp, ind = blk["coupled"], blk["independent"]
            pops_c = cp["by_ph"][str(PH_LOW)]["pops_complex"] if str(PH_LOW) in cp["by_ph"] else cp["by_ph"][list(cp["by_ph"])[0]]["pops_complex"]
            def pop(ph, which, lab, st):
                d = cp["by_ph"].get(str(ph)) or cp["by_ph"].get(f"{ph}")
                if d is None:
                    return None
                return (d[which].get(lab) or {}).get(st)
            dom = None
            per = {k: v for k, v in cp["per_site_independent"].items() if v is not None}
            if per:
                dom = max(per.items(), key=lambda kv: abs(kv[1]))
            his_b = [k for k, v in cp["sites_complex"].items() if v.get("resname") == "HIS" and v.get("side") == "binder"]
            row = dict(unit=unit, design_id=design, complex_source=csrc, prep=prep, termini_variant=termv,
                       free_binder_source=bsrc, free_target_source=tsrc, eps_in=eps,
                       ddG_coupled=cp["ddG"], ddG_independent=ind["ddG"], ddG_coupling_effect=cp["ddG"] - ind["ddG"],
                       ddG_coupled_tautsub=blk.get("ddG_coupled_tautsub"), ddG_independent_tautsub=blk.get("ddG_independent_tautsub"),
                       sign_coupled=("positive" if cp["ddG"] >= 0.30 else ("negative" if cp["ddG"] <= -0.30 else "neutral")),
                       n_sites=len(cp["sites_complex"]),
                       n_microstates_complex=cp["by_ph"][list(cp["by_ph"])[0]]["n_microstates"]["complex"],
                       dominant_site=(dom[0] if dom else None), dominant_site_term_kcal=(round(dom[1], 4) if dom else None),
                       missing_pka_sites=";".join(cp.get("missing_pka", [])),
                       dG_bind_pH74=cp["by_ph"][str(PH_REF)]["dG_bind"], dG_bind_pH60=cp["by_ph"][str(PH_LOW)]["dG_bind"],
                       binder_his_sites=";".join(sorted(his_b)))
            for lab in sorted(his_b):
                for ph in (PH_REF, PH_LOW):
                    for which, tagw in (("pops_complex", "bound"), ("pops_binder", "free")):
                        for st in ("HID", "HIE", "HIP"):
                            v = pop(ph, which, lab, st)
                            if v is not None:
                                row[f"f_{lab}_{st}_{tagw}_pH{ph:g}"] = round(v, 4)
            rows.append(row)
            for lab, rec in cp["sites_complex"].items():
                if "pka_int" not in rec:
                    continue
                srows.append(dict(unit=unit, design_id=design, complex_source=csrc, prep=prep, termini_variant=termv,
                                  free_binder_source=bsrc, free_target_source=tsrc, eps_in=eps, label=lab,
                                  side=rec["side"], chain=rec["chain"], resnum=rec["resnum"], resname=rec["resname"],
                                  d_partner_A=rec.get("d_partner_A"), pka_model=rec["pka_model"],
                                  pka_int_complex=rec["pka_int"], pka_int_free=cp["pka_int_free"].get(lab),
                                  pka_eff_complex=rec.get("pka_eff"), pka_eff_free=cp.get("pka_eff_free", {}).get(lab),
                                  delta_pka=(rec["pka_int"] - cp["pka_int_free"][lab]) if cp["pka_int_free"].get(lab) is not None else None,
                                  delta_pka_eff=((rec.get("pka_eff") - cp.get("pka_eff_free", {}).get(lab))
                                                 if (rec.get("pka_eff") is not None and cp.get("pka_eff_free", {}).get(lab) is not None) else None),
                                  site_term_independent_kcal=cp["per_site_independent"].get(lab),
                                  site_term_from_pka_int_kcal=cp.get("per_site_independent_from_pka_int", {}).get(lab),
                                  dE_tautomer_HID_minus_HIE_kcal=rec.get("dE_HID_protein")))
    df = pd.DataFrame(rows)
    sdf = pd.DataFrame(srows)
    out = f"{PROJ}/tables/ph_microstates_gb_v3.tsv"
    df.round(5).to_csv(out, sep="\t", index=False)
    outs = f"{PROJ}/tables/ph_microstates_gb_v3_sites.tsv"
    sdf.round(5).to_csv(outs, sep="\t", index=False)
    print(f"{len(df)} rows -> {out}\n{len(sdf)} site rows -> {outs}")
    if len(df):
        m = df[(df.eps_in == a.eps_in) & (df.free_binder_source == "binder") & (df.free_target_source == "target")]
        print(m[["design_id", "complex_source", "prep", "termini_variant", "ddG_coupled", "ddG_independent",
                 "ddG_coupling_effect", "dominant_site", "dominant_site_term_kcal"]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sites")
    s.add_argument("--cif", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--binder", default="Z")
    s.add_argument("--targets", default="A,B,C")
    s.add_argument("--max-sites", type=int, default=14)
    s.add_argument("--his-cut", type=float, default=12.0)
    s.add_argument("--acid-cut", type=float, default=8.0)
    def common(p):
        p.add_argument("--sites", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--platform", default="CPU")
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--salt", type=float, default=SALT_M)
        p.add_argument("--h-iter", type=int, default=600)
        p.add_argument("--termini", default="charged", choices=["charged", "neutralised"])
        p.add_argument("--no-three-body", action="store_true")
        p.add_argument("--cutoff-nm", type=float, default=2.0)
        p.add_argument("--mc-selftest", action="store_true",
                       help="validation: rebuild every model compound a second time and check determinism + pKa_int == pKa_model")
        p.add_argument("--eps-check", type=float, default=0.0,
                       help="validation: also build a single GBn2 force at this solute dielectric and compare with the analytic two-group separation")
        return p
    e = common(sub.add_parser("energies"))
    e.add_argument("--pdb", required=True)
    r = common(sub.add_parser("run"))
    r.add_argument("--system", required=True, choices=["complex", "binder", "target"])
    r.add_argument("--cif", default=None, help="alternative structure for this subsystem (free-state source)")
    r.add_argument("--renumber-shift", type=int, default=0, help="add this to the site residue numbers (numbering offset of --cif)")
    r.add_argument("--chain-rename", default="", help="OLD:NEW,... chain renaming applied to --cif before the subsystem is cut (e.g. A:Z for an ESMFold monomer)")
    tb = sub.add_parser("table")
    tb.add_argument("--gb-root", default=f"{D3}/gb")
    tb.add_argument("--eps-in", type=float, default=EPS_IN_MAIN)
    an = sub.add_parser("analyze")
    an.add_argument("--complex", required=True)
    an.add_argument("--binder", required=True)
    an.add_argument("--target", required=True)
    an.add_argument("--out-prefix", required=True)
    an.add_argument("--eps-in", type=float, default=EPS_IN_MAIN)
    a = ap.parse_args()
    if a.cmd == "sites":
        spec = select_sites(a.cif, a.binder, tuple(a.targets.split(",")), a.max_sites, a.his_cut, a.acid_cut)
        json.dump(spec, open(a.out, "w"), indent=1)
        print(json.dumps(dict(n_sites=spec["n_sites"], labels=[s["label"] for s in spec["sites"]], n_dropped=len(spec["dropped"]))))
    elif a.cmd == "energies":
        cmd_energies(a)
    elif a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "table":
        cmd_table(a)
    else:
        cmd_analyze(a)


if __name__ == "__main__":
    main()
