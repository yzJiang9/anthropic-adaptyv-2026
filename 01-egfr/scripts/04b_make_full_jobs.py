"""Round 1b: BindCraft v1 jobs on the FULL Domain III (306-484) so binders cannot exploit cropped-out residues."""
import json, os
E="/gpfs/gibbs/pi/gerstein/yj329/EGFR"
hot={"P2":"411,412,417","P3":"352,364","P4":"449,450,466"}
classes={"mini":[65,100],"mid":[100,150]}
plan={"P3_mini":4,"P2_mini":2,"P4_mini":1,"P3_mid":1}
os.makedirs(f"{E}/bindcraft/settings_full",exist_ok=True)
for k,n in plan.items():
    p,c=k.split("_")
    for r in range(1,n+1):
        name=f"F{k}_r{r}"
        d=dict(design_path=f"{E}/bindcraft/results_full/{name}/",binder_name=f"egfrF_{name}",starting_pdb=f"{E}/data/EGFR_D3_306-484.pdb",
               chains="A",target_hotspot_residues=hot[p],lengths=classes[c],number_of_final_designs=30)
        json.dump(d,open(f"{E}/bindcraft/settings_full/{name}.json","w"),indent=2); print(name)
