"""Summarise BindCraft round-1 progress: trajectories, MPNN candidates, accepted designs per job."""
import csv, os, glob
E="/gpfs/gibbs/pi/gerstein/yj329/EGFR/bindcraft/results"
def n(path):
    try: return sum(1 for _ in csv.DictReader(open(path)))
    except Exception: return 0
print(f"{'job':14s} {'traj':>5s} {'mpnn_scored':>11s} {'accepted':>8s}")
tot=[0,0,0]
for d in sorted(glob.glob(f"{E}/P*_r*")):
    t,m,a=n(f"{d}/trajectory_stats.csv"),n(f"{d}/mpnn_design_stats.csv"),n(f"{d}/final_design_stats.csv")
    print(f"{os.path.basename(d):14s} {t:5d} {m:11d} {a:8d}"); tot=[tot[0]+t,tot[1]+m,tot[2]+a]
print(f"{'TOTAL':14s} {tot[0]:5d} {tot[1]:11d} {tot[2]:8d}")
