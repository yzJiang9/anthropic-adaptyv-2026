"""Generate BindCraft target/advanced settings for each hotspot patch x length class, plus a smoke-test config."""
import json, sys
E="/gpfs/gibbs/pi/gerstein/yj329/EGFR"
R="/vast/palmer/apps/avx2/software/BindCraft/1.5.3-foss-2024a-CUDA-12.8.0"
hot=json.load(open(f"{E}/data/hotspot_sets.json"))
adv=json.load(open(f"{R}/settings_advanced/default_4stage_multimer_mpnn.json"))
adv["af_params_dir"]="/gpfs/gibbs/data/alphafold-2.3"      # contains params/params_model_*_multimer_v3.npz
adv["save_design_animations"]=False; adv["save_design_trajectory_plots"]=False   # save disk / file count
json.dump(adv,open(f"{E}/bindcraft/settings/advanced_round1.json","w"),indent=2)
smoke=dict(adv, max_trajectories=6, start_monitoring=100000)
json.dump(smoke,open(f"{E}/bindcraft/settings/advanced_smoke.json","w"),indent=2)
classes={"mini":[65,100],"mid":[100,150]}
def write(name,patch,lengths,nfinal):
    d=dict(design_path=f"{E}/bindcraft/results/{name}/",binder_name=f"egfr_{name}",
           starting_pdb=f"{E}/data/target_{patch}.pdb",chains="A",
           target_hotspot_residues=",".join(map(str,hot[patch])),lengths=lengths,number_of_final_designs=nfinal)
    json.dump(d,open(f"{E}/bindcraft/settings/{name}.json","w"),indent=2); return d
write("smoke_P2","P2",classes["mini"],1)  # smoke uses the same cropped target
plan={"P2_mini":3,"P2_mid":1,"P3_mini":3,"P3_mid":1,"P4_mini":1,"P1_mini":1}   # replicas per config
for k,n in plan.items():
    p,c=k.split("_")
    for r in range(1,n+1): write(f"{k}_r{r}",p,classes[c],30)
print("wrote settings for:",sorted(__import__('os').listdir(f"{E}/bindcraft/settings")))
