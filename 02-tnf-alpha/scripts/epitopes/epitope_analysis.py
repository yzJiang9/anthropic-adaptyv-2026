"""Interface analysis of TNF-alpha protomers with every binder instance (agent 'complexes').

Methods (documented in reports/target_dossier_part2_complexes.md):
  * biological unit: PDB assembly(ies) from the original mmCIF (gemmi), the ASU, or a crystal-symmetry rebuilt trimer (see complex_config.py)
  * heavy atoms only, hydrogens/waters/crystallisation additives removed, one conformer per residue (lowest altloc letter)
  * contact criterion : any TNF-residue heavy atom <= 4.5 A from any heavy atom of the binder instance (min_dist_A, n_contacts = #atom pairs)
  * burial criterion  : per-residue dSASA = SASA(residue in the TNF assembly alone) - SASA(residue in TNF assembly + this ONE binder instance),
                        Shrake-Rupley (biotite 1000 points), probe 1.4 A, ProtOr-style radii (element radii for non-standard groups)
  * residues listed   : min_dist <= 4.5 A  OR  dSASA >= 1.0 A^2.   epitope_class: both | contact_only | dSASA_only
  * TNF numbering     : see tnf_lib.map_tnf_chain  (human mature numbering; mouse chains -> human-equivalent position through the
                        human/mouse alignment, plus the native mouse mature position)
"""
import os, sys, json, itertools, collections
import numpy as np
import gemmi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tnf_lib as L
from complex_config import CONFIG

CONTACT_CUTOFF = 4.5
DSASA_MIN = 1.0              # A^2 : residue counted as buried
SEARCH = 8.0                 # A : radius for min-distance search
GROUP_MIN_PAIRS = 30         # heavy-atom pairs <= 4.5 A between two protomers to call them neighbours
DIMER_MIN_PAIRS = 100
MAJOR_FRAC = 0.20            # protomer is a 'major' contact partner of a binder if it carries >= 20 % of the binder's TNF dSASA ...
MAJOR_MIN_A2 = 50.0          # ... and >= 50 A^2

_UNI = None
def _uni():
    global _UNI
    if _UNI is None:
        h, m = L.load_uniprot_full()
        _UNI = (h, m, L.human_mouse_map())
    return _UNI


def rich_meta():
    return {e["rcsb_id"]: e for e in json.load(open(f"{L.PROJ}/references/complexes/rcsb_rich_metadata.json"))["entries"]}


def tnf_chain_names(rich, pid):
    """AUTH chain ids of polymer entities mapped to UniProt P01375 (human) / P06804 (mouse) by RCSB; verified by accession, not title."""
    s = set(); sp = None; acc = None
    for p in rich[pid]["polymer_entities"]:
        ci = p["rcsb_polymer_entity_container_identifiers"]
        accs = [r["database_accession"] for r in (ci["reference_sequence_identifiers"] or []) if r["database_name"] == "UniProt"]
        for a, spec in (("P01375", "human"), ("P06804", "mouse")):
            if a in accs:
                s |= set(ci["auth_asym_ids"]); sp = spec; acc = a
    return s, sp, acc


def declared_mutations(st_path):
    """(entity.pdbx_mutation text per entity id, set of (strand, seq_num) from _struct_ref_seq_dif) read from the original mmCIF."""
    doc = gemmi.cif.read(st_path)
    blk = doc.sole_block()
    ent = {}
    col = blk.find("_entity.", ["id", "pdbx_mutation"])
    for row in col:
        ent[row[0]] = row[1] if row[1] not in ("?", ".") else ""
    dif = set()
    d = blk.find("_struct_ref_seq_dif.", ["pdbx_pdb_strand_id", "pdbx_auth_seq_num", "details"])
    for row in d:
        dif.add((row[0], row[1].strip("'"), row[2].strip("'")))
    return ent, dif


# ----------------------------------------------------------------------------------------------------------------------
class Entry:
    """Loaded structure + numbering maps for one PDB entry."""
    def __init__(self, pid):
        self.pid = pid
        self.cfg = CONFIG[pid]
        self.path = f"{L.RAW}/{pid}.cif"
        self.st = gemmi.read_structure(self.path); self.st.setup_entities()
        self.rich = rich_meta()
        self.tnf_chains, self.species, self.tnf_acc = tnf_chain_names(self.rich, pid)
        assert self.species == self.cfg["species"], (pid, self.species, self.cfg["species"])
        uh, um, hm = _uni()
        self.resmaps = {}
        for ch in self.st[0]:
            if ch.name in self.tnf_chains:
                self.resmaps[ch.name] = L.map_tnf_chain(self.st, ch, self.species, uh, um, hm)
        self.rm_index = {}      # (chain, resnum, icode) -> row
        for cn, rm in self.resmaps.items():
            for r in rm.rows:
                self.rm_index[(cn, r["auth_resnum"], r["ins_code"])] = r
        self.ent_mut, self.dif = declared_mutations(self.path)

    def complexes(self):
        """List of (label, copies)."""
        cfg = self.cfg
        out = []
        if cfg["mode"] == "assembly":
            asm = {a.name: a for a in self.st.assemblies}
            for name in cfg["assemblies"]:
                if name in asm:
                    out.append((f"asm{name}", L.assembly_copies(asm[name])))
        elif cfg["mode"] == "asu":
            out.append(("ASU", [L.identity_copy("1")]))
        elif cfg["mode"] == "crystal":
            copies, rep = L.crystal_trimer_copies(self.st, self.tnf_chains, cfg["seed"])
            assert copies is not None, f"{self.pid}: crystal trimer not found"
            self.crystal_report = rep
            out.append(("crystal_trimer", copies))
        return out


def protomer_groups(cx, tnf_uids):
    """Group TNF protomers: trimers = triangles (all pairs >= GROUP_MIN_PAIRS), dimers = remaining pairs >= DIMER_MIN_PAIRS, else monomer."""
    idx = {u: L.unit_atom_idx(cx, [u]) for u in tnf_uids}
    pair = {}
    for a, b in itertools.combinations(tnf_uids, 2):
        _, _, d = L.contact_table(cx, idx[a], idx[b], CONTACT_CUTOFF)
        pair[(a, b)] = pair[(b, a)] = len(d)
    used = set(); groups = []
    tris = []
    for a, b, c in itertools.combinations(tnf_uids, 3):
        if min(pair[(a, b)], pair[(a, c)], pair[(b, c)]) >= GROUP_MIN_PAIRS:
            tris.append((pair[(a, b)] + pair[(a, c)] + pair[(b, c)], (a, b, c)))
    for _, t in sorted(tris, reverse=True):
        if not (set(t) & used):
            groups.append(list(t)); used |= set(t)
    pairs = sorted(((pair[(a, b)], (a, b)) for a, b in itertools.combinations(tnf_uids, 2)), reverse=True)
    for n, (a, b) in pairs:
        if n >= DIMER_MIN_PAIRS and a not in used and b not in used:
            groups.append([a, b]); used |= {a, b}
    for u in tnf_uids:
        if u not in used:
            groups.append([u]); used.add(u)
    return groups, pair


def binder_instances(cx, spec):
    """Instances (list of dicts with uids) of one binder spec inside a built complex."""
    out = []
    if spec["kind"] == "poly":
        ops = sorted({d["op"] for d in cx.units.values() if d["auth"] in spec["chains"] and d["kind"] == "binder_poly"})
        for op in ops:
            uids = [f"{ch}|{op}" for ch in spec["chains"]]
            if all(u in cx.units for u in uids):
                out.append(dict(uids=uids, op=op, label="+".join(spec["chains"]) + f"|{op}"))
    else:
        for u, d in cx.units.items():
            if d["kind"] == "ligand" and spec["resname"] in d["resnames"]:
                out.append(dict(uids=[u], op=d["op"], label=u))
    return out


def analyze_complex(E, label, copies):
    """Contacts + dSASA of every configured binder instance with the TNF protomers of one complex.  Returns dict."""
    ligs = [s["resname"] for s in E.cfg["binders"] if s["kind"] == "ligand"]
    cx = L.build_complex(E.st, copies, E.tnf_chains, ligand_resnames=ligs)
    tnf_uids = [u for u, d in cx.units.items() if d["kind"] == "tnf"]
    groups, pair = protomer_groups(cx, tnf_uids)
    T = L.atoms_of_kind(cx, "tnf")
    sasa_alone = L.sasa_per_atom(cx, T)
    alone_res = L.residue_sums(cx, T, sasa_alone)
    # residue annotation lookup for every TNF residue index
    def tnf_res_info(ridx):
        uid, resnum, icode, resname = cx.res_keys[ridx]
        chain = cx.units[uid]["auth"]
        r = E.rm_index.get((chain, resnum, icode))
        return uid, chain, resnum, icode, resname, r
    instances = []
    for spec in E.cfg["binders"]:
        for inst in binder_instances(cx, spec):
            B = L.unit_atom_idx(cx, inst["uids"])
            rc = L.residue_contacts(cx, T, B, CONTACT_CUTOFF, SEARCH)
            inc = np.concatenate([T, B])
            sasa_with = L.sasa_per_atom(cx, inc, compute_idx=T)
            n_t = len(T)
            with_res = L.residue_sums(cx, inc[:n_t], sasa_with[:n_t])
            rows = []
            for r in sorted(set(alone_res) | set(rc)):
                md, npairs, partners, nearest = rc.get(r, (None, 0, set(), ""))
                dS = alone_res.get(r, 0.0) - with_res.get(r, alone_res.get(r, 0.0))
                if (md is not None and md <= CONTACT_CUTOFF) or dS >= DSASA_MIN:
                    rows.append((r, md, npairs, partners if partners else {nearest}, dS))
            if not rows:
                continue
            # --- restrict to ONE TNF protomer group (trimer/dimer): the group carrying most of this binder's buried area.
            #     Protomers of other groups (neighbouring trimers in crowded ASUs / crystal or cluster contacts) are reported separately.
            grp_tot = collections.defaultdict(float)
            uid_grp = {u: gi for gi, g in enumerate(groups) for u in g}
            for r, md, npairs, partners, dS in rows:
                grp_tot[uid_grp[cx.res_keys[r][0]]] += max(dS, 0.0)
            best_gi = max(grp_tot, key=grp_tot.get)
            outside = collections.defaultdict(float)
            for r, md, npairs, partners, dS in rows:
                if uid_grp[cx.res_keys[r][0]] != best_gi:
                    outside[cx.res_keys[r][0]] += max(dS, 0.0)
            rows = [x for x in rows if uid_grp[cx.res_keys[x[0]][0]] == best_gi]
            if not rows:
                continue
            # per-protomer summary
            prot = collections.OrderedDict()
            for r, md, npairs, partners, dS in rows:
                uid = cx.res_keys[r][0]
                p = prot.setdefault(uid, dict(n_contact_res=0, n_buried_res=0, dSASA=0.0, n_pairs=0))
                if md is not None and md <= CONTACT_CUTOFF:
                    p["n_contact_res"] += 1
                if dS >= DSASA_MIN:
                    p["n_buried_res"] += 1
                p["dSASA"] += max(dS, 0.0)
                p["n_pairs"] += npairs
            tot = sum(p["dSASA"] for p in prot.values())
            order = sorted(prot.items(), key=lambda kv: -kv[1]["dSASA"])
            roles = {}
            for rank, (uid, p) in enumerate(order):
                major = (p["dSASA"] >= MAJOR_MIN_A2 and tot > 0 and p["dSASA"] / tot >= MAJOR_FRAC)
                roles[uid] = ("primary" if rank == 0 else ("secondary" if major else "minor")) if rank < 2 else ("tertiary" if major else "minor")
                p["major"] = bool(major) or rank == 0
            # group of primary protomer
            prim_uid = order[0][0]
            grp = next(g for g in groups if prim_uid in g)
            instances.append(dict(spec=spec, inst=inst, rows=rows, prot=prot, roles=roles, total_dSASA=tot, primary=prim_uid,
                                  group=grp, B=B, outside_group_dSASA=dict(outside)))
    return dict(label=label, cx=cx, tnf_uids=tnf_uids, groups=groups, pair_contacts=pair, instances=instances, T=T)


# ----------------------------------------------------------------------------------------------------------------------
# frames, rows, full run
# ----------------------------------------------------------------------------------------------------------------------
_REF = None
def ref1tnf():
    global _REF
    if _REF is None:
        _REF = L.load_1tnf_reference()
    return _REF


def instance_frame(E, cx, ins, orient):
    """Rigid-body map of this binder instance into the 1TNF frame (TNF protomer Cα superposition).
    One major protomer  -> that protomer is aligned to 1TNF chain A.
    >=2 major protomers -> groove protomers (L,R) with R = next(L) in the cyclic order consistent with 1TNF A->B->C are aligned to A,B
                           (+ the third protomer to C when the group is a trimer)."""
    ref = ref1tnf()
    prot = ins["prot"]; grp = ins["group"]
    order = [u for u, p in sorted(prot.items(), key=lambda kv: -kv[1]["dSASA"]) if u in grp]
    majors = [u for u in order if prot[u]["major"]]
    o = orient[tuple(grp)]
    nxt = o["next"]
    prim = ins["primary"]
    third = None
    if len(grp) == 1 or len(majors) <= 1:
        Lu, Ru = prim, None
        assign = [(prim, "A")]
        mode = "single-protomer alignment (primary -> 1TNF A)"
    else:
        if len(majors) == 2:
            pa, pb = majors
            if nxt.get(pa) == pb:
                Lu, Ru = pa, pb
            elif nxt.get(pb) == pa:
                Lu, Ru = pb, pa
            else:
                Lu, Ru = pa, pb
        else:
            Lu = prim; Ru = nxt.get(prim)
        assign = [(Lu, "A"), (Ru, "B")]
        if len(grp) == 3:
            third = nxt.get(Ru)
            if third is not None and third not in (Lu, Ru):
                assign.append((third, "C"))
        mode = f"groove alignment L->A, R->B{', third->C' if len(assign) == 3 else ''}"
    fit = L.fit_mapping(cx, E.rm_index, assign, ref)
    if fit is None:
        return None
    R, t, rmsd, npairs = fit
    # label every protomer of the group with the nearest 1TNF chain after the transform
    cen = {c: np.mean(list(ref[c].values()), axis=0) for c in "ABC"}
    labels = {}
    for u in grp:
        ca = L.protomer_ca(cx, u, E.rm_index)
        if not ca:
            continue
        c = np.mean(list(ca.values()), axis=0) @ R.T + t
        labels[u] = min(cen, key=lambda k: np.linalg.norm(cen[k] - c))
    return dict(R=R, t=t, rmsd=rmsd, npairs=npairs, mode=mode, L=Lu, Rr=Ru, third=third, labels=labels, assign=assign)


def side_of(u, fr):
    if fr is None:
        return ""
    if u == fr["L"]:
        return "L" if fr["Rr"] is not None else "primary_only"
    if u == fr["Rr"]:
        return "R"
    if u == fr["third"]:
        return "third"
    return "other"


def instance_records(E, res, ins, fr):
    cx = res["cx"]
    spec = ins["spec"]
    recs = []
    prot = ins["prot"]
    chain_names = ",".join(spec["chains"]) if spec["kind"] == "poly" else spec["resname"]
    for r, md, npairs, partners, dS in ins["rows"]:
        uid, resnum, icode, resname = cx.res_keys[r]
        chain = cx.units[uid]["auth"]
        info = E.rm_index.get((chain, resnum, icode))
        contact = md is not None and md <= CONTACT_CUTOFF
        buried = dS >= DSASA_MIN
        cls = "both" if (contact and buried) else ("contact_only" if contact else "dSASA_only")
        declared = bool(info and info["mismatch"] and any(d[0] == chain and d[1] == str(resnum) for d in E.dif))
        hm = info["human_mature"] if info else None
        recs.append(dict(
            pdb_id=E.pid, binder_class=spec["cls"], binder_name=spec["name"],
            tnf_chain=chain, tnf_protomer_role=ins["roles"].get(uid, "minor"),
            tnf_auth_resnum=resnum, tnf_ins_code=icode,
            tnf_mature_position=("" if hm is None else int(hm)), residue=resname,
            min_dist_A=("" if md is None else round(float(md), 2)), dSASA_A2=round(float(dS), 1), n_contacts=int(npairs),
            interface_partner_chain=",".join(sorted(partners)),
            # ---- extra columns
            assembly_id=res["label"], binder_subclass=spec["sub"], binder_instance=ins["inst"]["label"], tnf_instance=uid,
            tnf_species=E.species,
            tnf_native_mature_position=("" if not info or info["native_mature"] is None else int(info["native_mature"])),
            tnf_uniprot_position=("" if not info or info["uniprot_pos"] is None else int(info["uniprot_pos"])),
            official_residue=(info["wt_aa"] if info and info["wt_aa"] else ""),
            observed_residue_1letter=(info["one"] if info else ""),
            differs_from_official=(1 if info and info["mismatch"] else 0), declared_engineered=int(declared),
            contact_4p5=int(contact), dSASA_ge1=int(buried), epitope_class=cls,
            groove_side=side_of(uid, fr), frame_chain_1TNF=(fr["labels"].get(uid, "") if fr else ""),
            protomer_dSASA_total_A2=round(prot[uid]["dSASA"], 1), binder_total_dSASA_A2=round(ins["total_dSASA"], 1),
            tnf_group_size=len(ins["group"]), binder_chains=chain_names))
    return recs


def run_entry(pid, with_frames=True):
    E = Entry(pid)
    out = []
    for label, copies in E.complexes():
        res = analyze_complex(E, label, copies)
        orient = {}
        if with_frames:
            for g in res["groups"]:
                orient[tuple(g)] = L.group_orientation(res["cx"], E.rm_index, g, ref1tnf())
        for ins in res["instances"]:
            fr = instance_frame(E, res["cx"], ins, orient) if with_frames else None
            recs = instance_records(E, res, ins, fr)
            out.append(dict(pid=pid, E=E, res=res, ins=ins, frame=fr, orient=orient, records=recs))
    return E, out
