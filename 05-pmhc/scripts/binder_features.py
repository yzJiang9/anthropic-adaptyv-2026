"""Per-residue features of a binder in a Boltz-2 complex model (shared by ablation_controls_audit.py and make_ablation_binders.py --mode scan).

residue_features(cif) -> (seq, rSASA, hla_contact, pep_contact)
  rSASA          relative SASA of each residue in the binder ALONE (chain extracted from the complex; ProtOr radii, 1.4 A probe; Tien et al. 2013 theoretical maximum areas)
  hla_contact    residue has a heavy atom within 5 A of HLA or beta2m
  pep_contact    residue has a heavy atom within 5 A of the peptide
Chain roles come from the sequences (pmhc_checks.structure_roles), never from chain letters."""
import sys
from pathlib import Path
import numpy as np, gemmi
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import pmhc_checks as C

MAXASA = dict(A=129.0, R=274.0, N=195.0, D=193.0, C=167.0, Q=225.0, E=223.0, G=104.0, H=224.0, I=197.0, L=201.0, K=236.0, M=224.0, F=240.0, P=159.0, S=155.0, T=172.0, W=285.0, Y=263.0, V=174.0)
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)


def residue_features(cif: Path):
    import biotite.structure as bs, biotite.structure.io.pdbx as pdbx
    ident = C.structure_roles(cif); bch = [c for c, r in ident.items() if r == "BINDER"][0]; role = {r: c for c, r in ident.items()}
    arr = pdbx.get_structure(pdbx.CIFFile.read(str(cif)), model=1, use_author_fields=False); arr = arr[bs.filter_amino_acids(arr)]
    b = arr[arr.chain_id == bch]
    res_sasa = bs.apply_residue_wise(b, bs.sasa(b, vdw_radii="ProtOr", probe_radius=1.4), np.nansum)
    names = bs.get_residues(b)[1]
    seq = "".join(gemmi.find_tabulated_residue(n).one_letter_code.upper() for n in names)
    rs = np.array([s / MAXASA.get(o, 200.0) for s, o in zip(res_sasa, seq)])
    st = gemmi.read_structure(str(cif)); m = st[0]; ns = gemmi.NeighborSearch(m, st.cell, 5).populate()
    hla, pep = np.zeros(len(seq), bool), np.zeros(len(seq), bool)
    for i, res in enumerate(m[bch]):
        for at in res:
            for mk in ns.find_atoms(at.pos, "\0", radius=5.0):
                cn = mk.to_cra(m).chain.name
                if cn in (role.get("HLA"), role.get("B2M")): hla[i] = True
                elif cn == role.get("PEPTIDE"): pep[i] = True
    return seq, rs, hla, pep
