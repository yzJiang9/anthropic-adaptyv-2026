#!/usr/bin/env python
"""Step 7: test the prepared files with BoltzGen's own CPU-only tools (no GPU, nothing is designed).

For every test case a scratch design spec (binder 'Z' of 80..90 aa + the prepared target file with chains A,B,C included and
`binding_types` on chosen residues) is written to targets/prepared/boltzgen_check/specs/, `boltzgen check` is run
(CPU only, ~25 s) and the viewer mmCIF it writes (residues marked as binding get B-factor 80) is parsed to confirm that
  * the intended residues on the intended chains are marked (and nothing else), with the expected residue names,
  * all three chains keep their resolved residues (152 human / 148 mouse) and the resolved sequence equals the official sequence.
A second tool, helpers/boltzgen_parse_probe.py (BoltzGen's own parse_mmcif / parse_pdb), shows what BoltzGen reads for the full chains:
chain names, residue count (157 / 156), the complete residue-name sequence (must equal the official sequence), unresolved positions,
res_idx, and a coordinate comparison with gemmi.  A negative control feeds the prepared PDB to BoltzGen: its PDB parser (0.3.2) aligns the SEQRES sequence only to entity.subchains[0],
so chains B and C of a homotrimer exist but have NO resolved atoms (0 present residues) - which is why the .cif files are the BoltzGen inputs.

Indexing convention verified here: the integer used in `binding: <n>` = label_seq_id of the chain in the CIF = position in
_entity_poly_seq = mature_position (also for chains with unmodelled leading residues and for 2TNF, whose author numbers differ).

Commands (copied into boltzgen_check/commands.txt):
  export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$TNF/environment/cache/hf TMPDIR=$TNF/environment/cache/tmp \
         XDG_CACHE_HOME=$TNF/environment/cache/xdg PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
  $EGFR/tools/boltzgen_venv/bin/boltzgen check <spec.yaml> --output <outdir> --moldir <EGFR cache>/.../mols.zip
(--moldir is given as a local file so that no Hugging Face call / lock file is created inside the read-only EGFR directory.)
"""
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import gemmi

sys.path.insert(0, str(Path(__file__).parent))
from common import BGCHECK, OFFICIAL, PREP, PROJ, THREE2ONE, SCRIPTS, sha256_file, utc_now, write_tsv  # noqa: E402

EGFR = Path("/gpfs/gibbs/pi/gerstein/yj329/EGFR")
BG = EGFR / "tools" / "boltzgen_venv" / "bin" / "boltzgen"
PY = EGFR / "tools" / "boltzgen_venv" / "bin" / "python"
PROBE = SCRIPTS / "helpers" / "boltzgen_parse_probe.py"

# test cases: name -> (species, target file, {chain: [positions]}, expected residue names {(chain,pos): 3-letter}, description)
CASES = {
    "human_coordinator_spec": ("human", "human_trimer.cif", {"A": [32], "B": [146]}, {("A", 32): "ARG", ("B", 146): "GLU"},
                               "coordinator's scratch spec: chain A binding 32 (ARG32), chain B binding 146 (GLU146)"),
    "human_full_spec": ("human", "human_trimer.cif", {"A": [6, 32, 143, 157], "B": [9, 143, 146], "C": [143, 157]},
                        {("A", 6): "ARG", ("A", 32): "ARG", ("A", 143): "ASP", ("A", 157): "LEU", ("B", 9): "SER", ("B", 143): "ASP", ("B", 146): "GLU",
                         ("C", 143): "ASP", ("C", 157): "LEU"},
                        "human design target: first modelled residue (6), ends (157), Asp143 on chains A, B, C"),
    "human_asdeposited_spec": ("human", "human_trimer_1TNF_asdeposited.cif", {"A": [143], "B": [143], "C": [143]},
                               {("A", 143): "LEU", ("B", 143): "LEU", ("C", 143): "LEU"},
                               "REFERENCE-ONLY file: BoltzGen reads Leu143 (1TNF as deposited) - confirms why it must not be used as target"),
    "mouse_coordinator_analog_spec": ("mouse", "mouse_trimer.cif", {"A": [32], "B": [145]}, {("A", 32): "ARG", ("B", 145): "GLU"},
                                      "mouse analogue of the coordinator's spec via the alignment: human R32 -> mouse R32, human E146 -> mouse E145"),
    "mouse_full_spec": ("mouse", "mouse_trimer.cif", {"A": [9, 32, 72, 73, 142, 156], "B": [73, 142, 145], "C": [142, 156]},
                        {("A", 9): "SER", ("A", 32): "ARG", ("A", 72): "TYR", ("A", 73): "VAL", ("A", 142): "ASP", ("A", 156): "LEU", ("B", 73): "VAL",
                         ("B", 142): "ASP", ("B", 145): "GLU", ("C", 142): "ASP", ("C", 156): "LEU"},
                        "mouse design target: label_seq_id 72 (TYR, author 72) vs 73 (VAL, author 74) across the numbering jump, aligned Asp142, last residue 156 (author 157)"),
}
NEGATIVE = ("human_pdb_negative_control_spec", "human_trimer.pdb", {"A": [32], "B": [146]})
N_RESOLVED = {"human": 152, "mouse": 148}
FIRST_RESOLVED = {"human": 6, "mouse": 9}
UNRESOLVED_ATOMS = {"human": 18, "mouse": 0}   # 1TNF Arg6 side chains (6 atoms x 3 chains); 2TNF none


def env():
    e = dict(os.environ)
    tnf = str(PROJ)
    e.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", HF_HOME=f"{tnf}/environment/cache/hf", TMPDIR=f"{tnf}/environment/cache/tmp",
             XDG_CACHE_HOME=f"{tnf}/environment/cache/xdg", PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    Path(e["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    return e


def spec_text(target, marks):
    lines = ["# scratch BoltzGen design spec written by scripts/targets/s07_boltzgen_check.py (used ONLY with `boltzgen check`)",
             "entities:", "  - protein:", "      id: Z", "      sequence: 80..90", "  - file:", f"      path: ../../{target}", "      include:"]
    for c in "ABC":
        lines += ["        - chain:", f"            id: {c}"]
    lines += ["      binding_types:"]
    for c, pos in marks.items():
        lines += ["        - chain:", f"            id: {c}", f"            binding: {','.join(map(str, pos))}"]
    return "\n".join(lines) + "\n"


def run_check(name, target, marks, mols, ev):
    spec = BGCHECK / "specs" / f"{name}.yaml"
    spec.write_text(spec_text(target, marks))
    out = BGCHECK / "out" / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(BG), "check", str(spec), "--output", str(out), "--moldir", str(mols)]
    t0 = time.time()
    p = subprocess.run(cmd, env=ev, capture_output=True, text=True)
    dt = time.time() - t0
    log = BGCHECK / "logs" / f"{name}.log"
    log.write_text(f"# command: {' '.join(cmd)}\n# exit code: {p.returncode}\n# wall time: {dt:.1f} s\n# started UTC: {utc_now()}\n\n--- stdout ---\n{p.stdout}\n--- stderr ---\n{p.stderr}\n")
    return cmd, p, dt, spec, out


def analyse_output(name, sp, marks_expected, out_dir, p):
    res = dict(name=name, species=sp)
    cif = out_dir / f"{name}.cif"
    res["output_cif_exists"] = cif.exists()
    m = re.search(r"There are (\d+) unresolved residues and (\d+) unresolved atoms in the target", p.stdout)
    # boltzgen/cli/boltzgen.py prints this line only when there is at least one unresolved residue or atom (checked in the source),
    # so a missing line means 0 / 0 (leading unresolved residues are trimmed beforehand and are reported separately)
    res["unresolved_residues_reported"] = int(m.group(1)) if m else 0
    res["unresolved_atoms_reported"] = int(m.group(2)) if m else 0
    res["unresolved_message_printed"] = bool(m)
    m = re.search(r"Total designed residues: (\d+)", p.stdout)
    res["designed_residues_reported"] = int(m.group(1)) if m else None
    res["leading_unresolved_reported"] = re.findall(r"Leading unresolved:\s+(\S+)", p.stdout)
    if not cif.exists():
        return res
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    found, chains = {}, {}
    ok_seq = True
    for ch in st[0]:
        pol = list(ch.get_polymer())
        chains[ch.name] = dict(n_resolved=len(pol), first_label_seq=int(pol[0].label_seq), last_label_seq=int(pol[-1].label_seq),
                               auth_equals_label=all(int(r.seqid.num) == int(r.label_seq) for r in pol))
        seq = "".join(THREE2ONE.get(r.name, "X") for r in pol)
        ref_seq = OFFICIAL[sp] if "asdeposited" not in name else OFFICIAL[sp][:142] + "L" + OFFICIAL[sp][143:]   # 1TNF as deposited: Leu143
        exp = ref_seq[int(pol[0].label_seq) - 1:int(pol[-1].label_seq)]
        # resolved residues must be contiguous 6/9..N and equal the official residues at those positions
        contiguous = [int(r.label_seq) for r in pol] == list(range(int(pol[0].label_seq), int(pol[-1].label_seq) + 1))
        chains[ch.name]["resolved_sequence_equals_official_slice"] = (seq == exp and contiguous)
        ok_seq &= chains[ch.name]["resolved_sequence_equals_official_slice"]
        for r in pol:
            bs = {round(a.b_iso, 1) for a in r}
            if 80.0 in bs:
                found[(ch.name, int(r.label_seq))] = r.name
    res["chains_in_output"] = chains
    res["marked_residues_found"] = {f"{c}{k}": v for (c, k), v in sorted(found.items())}
    res["marked_residues_expected"] = {f"{c}{k}": v for (c, k), v in sorted(marks_expected.items())}
    res["marked_set_equals_expected"] = (found == marks_expected)
    res["all_three_chains_keep_resolved_residues"] = (sorted(chains) == ["A", "B", "C"] and all(v["n_resolved"] == N_RESOLVED[sp] for v in chains.values()))
    res["first_resolved_is_expected"] = all(v["first_label_seq"] == FIRST_RESOLVED[sp] for v in chains.values())
    res["resolved_sequences_equal_official"] = ok_seq if "asdeposited" not in name else None
    res["resolved_sequences_equal_1TNF_as_deposited"] = ok_seq if "asdeposited" in name else None
    res["unresolved_atoms_as_expected"] = (res["unresolved_atoms_reported"] == UNRESOLVED_ATOMS[sp] and res["unresolved_residues_reported"] == 0)
    res["PASS"] = bool(res["marked_set_equals_expected"] and res["all_three_chains_keep_resolved_residues"] and res["first_resolved_is_expected"]
                       and ok_seq and res["unresolved_atoms_as_expected"] and p.returncode == 0)
    return res


def main():
    if not (BG.exists() and PY.exists()):
        print("BoltzGen venv not found under", EGFR, "- skipping (results from the earlier run stay in boltzgen_check/)")
        return 0
    mols = sorted(glob.glob(str(EGFR / "tools" / "cache_boltzgen" / "models" / "datasets--boltzgen--inference-data" / "snapshots" / "*" / "mols.zip")))[0]
    for sub in ("specs", "out", "logs"):
        (BGCHECK / sub).mkdir(parents=True, exist_ok=True)
    marker = BGCHECK / ".time_marker"
    marker.write_text(utc_now())
    ev = env()
    results, commands = [], []
    for name, (sp, target, marks, expect, desc) in CASES.items():
        cmd, p, dt, spec, out = run_check(name, target, marks, mols, ev)
        commands.append(" ".join(cmd))
        r = analyse_output(name, sp, expect, out, p)
        r.update(description=desc, target_file=target, target_sha256=sha256_file(PREP / target), exit_code=p.returncode, wall_s=round(dt, 1))
        results.append(r)
        print(f"{name}: exit {p.returncode}, marked {r.get('marked_residues_found')}, chains {{{', '.join(f'{c}:{v['n_resolved']}' for c, v in r.get('chains_in_output', {}).items())}}} -> {'PASS' if r.get('PASS') else 'FAIL'}")
    # negative control
    nname, ntarget, nmarks = NEGATIVE
    cmd, p, dt, spec, out = run_check(nname, ntarget, nmarks, mols, ev)
    commands.append(" ".join(cmd))
    neg = dict(name=nname, target_file=ntarget, exit_code=p.returncode, wall_s=round(dt, 1), stdout_tail=p.stdout.strip().splitlines()[-6:],
               stderr_tail=p.stderr.strip().splitlines()[-4:])
    cif = out / f"{nname}.cif"
    if cif.exists():
        st = gemmi.read_structure(str(cif))
        neg["output_chains"] = {ch.name: len(list(ch.get_polymer())) for ch in st[0]}
    print(f"{nname}: exit {p.returncode}; output chains {neg.get('output_chains')}; stderr tail: {neg['stderr_tail'][-1:] }")

    # --- BoltzGen's own parsers on the full chains
    probe_json = BGCHECK / "parse_probe.json"
    files = [PREP / "human_trimer.cif", PREP / "human_trimer_1TNF_asdeposited.cif", PREP / "mouse_trimer.cif", PREP / "human_trimer.pdb", PREP / "mouse_trimer.pdb"]
    cmd = [str(PY), str(PROBE), mols, str(probe_json)] + [str(f) for f in files]
    commands.append(" ".join(cmd))
    t0 = time.time()
    p = subprocess.run(cmd, env=ev, capture_output=True, text=True)
    (BGCHECK / "logs" / "parse_probe.log").write_text(f"# command: {' '.join(cmd)}\n# exit code: {p.returncode}\n# wall time: {time.time()-t0:.1f} s\n\n{p.stdout}\n{p.stderr}\n")
    probe = json.load(open(probe_json))
    probe_checks = {}
    for f in files:
        e = probe["files"][str(f)]
        sp = "human" if f.name.startswith("human") else "mouse"
        c = e.get("chains", {})
        full_ok = bool(c) and sorted(c) == ["A", "B", "C"] and all(v["sequence"] == OFFICIAL[sp] if "asdeposited" not in f.name else
                                                                   v["sequence"] == OFFICIAL[sp][:142] + "L" + OFFICIAL[sp][143:] for v in c.values())
        probe_checks[f.name] = dict(parser=e["parser"], error=e.get("error"), chains=sorted(c), n_residues={k: v["n_residues"] for k, v in c.items()},
                                    n_atoms_present={k: v["n_atoms_present"] for k, v in c.items()},
                                    present_positions={k: v["present_positions_1based"] for k, v in c.items()},
                                    entity_sequence_equals_official=(full_ok if "asdeposited" not in f.name else None),
                                    sequence_equals_1TNF_as_deposited=(full_ok if "asdeposited" in f.name else None),
                                    unresolved={k: v["unresolved_positions_1based"] for k, v in c.items()},
                                    residue_at_143={k: v["residue_name_by_position"].get("143") for k, v in c.items()},
                                    residue_at_142={k: v["residue_name_by_position"].get("142") for k, v in c.items()},
                                    res_idx_0_based_contiguous=all(v["res_idx_is_0_to_n_minus_1"] for v in c.values()) if c else None,
                                    max_coord_dev_vs_gemmi_A=max((v["max_abs_coord_deviation_vs_gemmi"] for v in c.values()), default=None),
                                    names_mismatch_vs_gemmi=sum(v["names_mismatch_vs_gemmi"] for v in c.values()) if c else None,
                                    arg_NH1_NH2_swapped_by_boltzgen={k: v["arg_NH1_NH2_swapped_by_boltzgen"] for k, v in c.items()})
    # --- EGFR directory must be untouched (read-only reference)
    q = subprocess.run(f"find {EGFR}/tools/cache_boltzgen {EGFR}/boltzgen {EGFR}/tools/boltzgen_venv -newer {marker} 2>/dev/null | head -20", shell=True, capture_output=True, text=True)
    modified = [l for l in q.stdout.splitlines() if l.strip()]
    summary = dict(generated_utc=utc_now(), boltzgen_version=probe.get("boltzgen_version"), gemmi_in_boltzgen_venv=probe.get("gemmi_version"),
                   mols_zip=mols, cpu_only=True, commands=commands, cases=results, negative_control_pdb=neg, parse_probe=probe_checks,
                   egfr_entries_modified_during_run=modified,
                   indexing_convention="binding/include index = label_seq_id (1-based, per chain) = position in _entity_poly_seq = mature_position; "
                                       "verified for human (1TNF-based) and mouse (2TNF-based, author numbers differ from label_seq_id after position 72)",
                   all_cases_pass=all(r.get("PASS") for r in results))
    json.dump(summary, open(BGCHECK / "boltzgen_check_summary.json", "w"), indent=2, default=str)
    (BGCHECK / "commands.txt").write_text("# environment: PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=$TNF/environment/cache/hf TMPDIR=$TNF/environment/cache/tmp "
                                          "XDG_CACHE_HOME=$TNF/environment/cache/xdg PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2\n" + "\n".join(commands) + "\n")
    rows = []
    for r in results:
        rows.append(dict(test=r["name"], target=r["target_file"], expected_marked=",".join(f"{k}:{v}" for k, v in r["marked_residues_expected"].items()),
                         found_marked=",".join(f"{k}:{v}" for k, v in r["marked_residues_found"].items()),
                         chains_resolved="/".join(str(r["chains_in_output"][c]["n_resolved"]) for c in "ABC"), unresolved_atoms_reported=r["unresolved_atoms_reported"],
                         resolved_sequences_equal_official=(r["resolved_sequences_equal_official"] if r["resolved_sequences_equal_official"] is not None else "n/a (as-deposited: equals 1TNF sequence=%s)" % r["resolved_sequences_equal_1TNF_as_deposited"]), PASS=r["PASS"], exit_code=r["exit_code"], wall_s=r["wall_s"]))
    write_tsv(BGCHECK / "RESULTS.tsv", rows, ["test", "target", "expected_marked", "found_marked", "chains_resolved", "unresolved_atoms_reported",
                                               "resolved_sequences_equal_official", "PASS", "exit_code", "wall_s"])
    print("EGFR entries modified during run:", modified)
    print("parse probe:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('error', 'chains', 'entity_sequence_equals_official', 'sequence_equals_1TNF_as_deposited', 'residue_at_143', 'max_coord_dev_vs_gemmi_A')} for k, v in probe_checks.items()}, default=str)[:1800])
    print("ALL CASES PASS:", summary["all_cases_pass"])
    return 0 if summary["all_cases_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
