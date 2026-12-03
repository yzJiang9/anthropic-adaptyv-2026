"""Shared helpers for the TASK-I (ionization) analysis. Python only; no heavy compute.

Numbering conventions used everywhere in targets/ph/**:
  mature_position  = 1 for the first residue of the soluble construct (human V=1 ... L=157;
                     mouse L=1 ... L=156).  This is ALSO the residue number inside every structure file
                     that is analysed (targets/prepared/*.pdb use mature numbering).
  auth_resnum      = PDB author residue number of the source entry (1TNF, 2TNF).  human: auth == mature.
                     mouse (2TNF): the entry uses human-style numbering with residue 73 skipped, hence
                     auth == mature for mature<=72 and auth == mature+1 for mature>=73 (derived and
                     verified atom-by-atom against targets/raw/2TNF-assembly1.cif in s01, not assumed).
  uniprot_position = mature + 76 (human P01375) or mature + 79 (mouse P06804).
"""
import os
import hashlib
import json
import datetime

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PH = os.path.join(PROJ, "targets", "ph")
INP = os.path.join(PH, "input")
PROPKA_RAW = os.path.join(PH, "propka_raw")
ELEC = os.path.join(PH, "electrostatics")
RAW = os.path.join(PROJ, "targets", "raw")
PREPARED = os.path.join(PROJ, "targets", "prepared")
EPI = os.path.join(PROJ, "references", "epitope_sets")

HUMAN_SEQ = ("VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLDFAESGQVYFGIIAL")
MOUSE_SEQ = ("LRSSSQNSSDKPVAHVVANHQVEEQLEWLSQRANALLANGMDLKDNQLVVPADGLYLVYSQVLFKGQGCPDYVLLTHTVSRFAISYQEKVNLLSAVKSPCPKDTPEGAELKPWYEPIYLGGVFQLEKGDQLSAEVNLPKYLDFAESGQVYFGVIAL")
OFFICIAL = {"human": HUMAN_SEQ, "mouse": MOUSE_SEQ}
UNIPROT_OFFSET = {"human": 76, "mouse": 79}   # uniprot = mature + offset
CHAINS = ["A", "B", "C"]
# adjacent-protomer pairs (receptor grooves); chain letters are kept as in the PDB entries
GROOVE_PAIRS = ["A-B", "B-C", "C-A"]

THREE2ONE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G',
    'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S',
    'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'}
ONE2THREE = {v: k for k, v in THREE2ONE.items()}

# PROPKA 3.5.1 model pKa values, copied from propka/propka.cfg of the installed package
MODEL_PKA = {'C-': 3.20, 'ASP': 3.80, 'GLU': 4.50, 'HIS': 6.50, 'CYS': 9.00, 'TYR': 10.00,
             'LYS': 10.50, 'ARG': 12.50, 'N+': 8.00}
# charge of the protonated form: +1 for bases (HIS, LYS, ARG, N+), 0 for acids (charge -1 after loss of H+)
BASES = {'HIS', 'LYS', 'ARG', 'N+'}
ACIDS = {'ASP', 'GLU', 'C-', 'CYS', 'TYR'}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def hh_charge(group, pka, ph):
    """Henderson-Hasselbalch charge of a titratable group (group = PROPKA group type)."""
    import math
    if group in BASES:
        return 1.0 / (1.0 + 10.0 ** (ph - pka))
    return -1.0 / (1.0 + 10.0 ** (pka - ph))


def pdb_auth_from_mature(species, mature):
    """PDB author residue number of the source entry (1TNF / 2TNF) for a mature position (verified in s01)."""
    if species == "human":
        return int(mature)
    return int(mature) if int(mature) <= 72 else int(mature) + 1


def mature_from_auth(species, auth):
    if species == "human":
        return int(auth)
    return int(auth) if int(auth) <= 72 else int(auth) - 1


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def dump_json(obj, path):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=False)
