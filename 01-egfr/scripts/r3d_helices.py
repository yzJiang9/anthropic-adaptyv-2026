"""Tier-D helix library: ideal helices (18/21/24 aa) with 4-5 His on one face in i,i+3,i+4,i+7 (+i+11) patterns; other positions Ala/Ser/Thr/Gln near the His face, Glu/Lys/Gln/Ala/Ser on the back.
usage: python r3d_helices.py <out.tsv>"""
import sys, csv, random
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import numpy as np, math
from math import atan2
OFFS = {"o1": (0, 3, 4, 7), "o2": (0, 3, 4, 7, 11), "o3": (0, 3, 4, 7, 8), "o4": (0, 3, 7, 10), "o5": (0, 4, 7, 11)}
def wheel_class(L, his):
    ang = np.deg2rad([100.0 * k for k in range(1, L + 1)]); ha = ang[[p - 1 for p in his]]
    centre = atan2(np.sin(ha).mean(), np.cos(ha).mean()); d = np.abs(np.rad2deg(np.angle(np.exp(1j * (ang - centre)))))
    return ["face" if x <= 45 else "flank" if x <= 100 else "back" for x in d]
def make_seq(L, his, rng):
    cls = wheel_class(L, his); s = []
    for k in range(1, L + 1):
        if k in his: s.append("H"); continue
        c = cls[k - 1]
        s.append(rng.choice(list("AAASSTQ")) if c == "face" else rng.choice(list("AAASQQT")) if c == "flank" else rng.choice(list("EEKKQAS")))
    if 1 not in his: s[0] = rng.choice("ST")
    return "".join(s)
if __name__ == "__main__":
    rng = random.Random(7); rows = []
    for L in (18, 21, 24):
        for name, offs in OFFS.items():
            span = max(offs); mid = (L - span) // 2 + 1
            for shift in (-3, 0, 3):
                s0 = mid + shift
                if s0 < 2 or s0 + span > L - 1: continue
                his = [s0 + o for o in offs]; seq = make_seq(L, his, rng)
                rows.append(dict(id=f"h{L}{name}s{s0}", L=L, pattern=name, his=",".join(map(str, his)), seq=seq))
    with open(sys.argv[1], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "L", "pattern", "his", "seq"], delimiter="\t"); w.writeheader(); w.writerows(rows)
    print(len(rows)); [print(r["id"], r["his"], r["seq"]) for r in rows]
