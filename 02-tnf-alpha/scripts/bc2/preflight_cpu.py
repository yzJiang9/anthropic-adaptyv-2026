#!/usr/bin/env python
"""CPU-only dry check of a BC2 campaign JSON (run with the BC2 venv python, JAX_PLATFORMS=cpu): resolves the layered settings exactly as
'bindcraft design' does, runs BC2's own preflight (checkpoints, target parsing incl. hotspot flags, output folder, feature conflicts)
and prints the resolved acceptance filters, the padded complex size and BC2's per-worker GPU-memory estimate. Starts no design, writes nothing.
usage: JAX_PLATFORMS=cpu $BC2_VENV/bin/python preflight_cpu.py config.json [more.json ...]"""
import json, os, sys
from bindcraft.settings import read_settings, build_design_settings
from bindcraft.preflight import cleaned_campaign_settings, preflight_campaign
from bindcraft.model_weights import model_weights
from bindcraft.design_workers import estimate_design_memory_gb
from bindcraft.protein_preparation import design_residue_count, prepare_targets
from bindcraft.protein import ResidueFlags, has_residue_flag

for path in sys.argv[1:]:
    s = cleaned_campaign_settings(read_settings(path))
    af2, mpnn = model_weights()
    # resume=True so that an existing campaign folder does not count as a problem here
    ck = preflight_campaign({**s, "resume": True}, s["project_folder"], af2, mpnn)
    ds = build_design_settings(s)
    n = design_residue_count(s)
    tg = prepare_targets(ds)
    print(f"== {os.path.basename(path)}")
    print("  af2 params:", af2, "| mpnn:", mpnn, "| checkpoints found:", len(ck))
    print("  padded complex residues (max binder length):", n, "| BC2 per-worker GPU estimate GB: %.1f" % estimate_design_memory_gb(n))
    for name, t in tg.items():
        print(f"  target {name}: {len(t)} residues, hotspot-flagged {int(has_residue_flag(t.flags, ResidueFlags.HOTSPOT).sum())}")
    print("  filters:", json.dumps(s.get("filters"), default=str))
    print("  thresholds:", {k: v for k, v in s.items() if k.startswith(("min_", "max_")) and not k.startswith("min_plddt_s")})
    print("  aa_bias:", s.get("aa_bias"), "| lengths:", s.get("binder_lengths"), "| seed:", s.get("campaign_seed"))
