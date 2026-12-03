"""Parser for PROPKA 3.5.1 .pka files (determinant section + summary section)."""
import re
import math

GROUP_TOKENS = {"ASP", "GLU", "C-", "HIS", "CYS", "TYR", "LYS", "ARG", "N+", "SER", "THR", "TRP", "AMD", "BBN", "BBC", "ROH", "CG", "C2N"}


def _f(x):
    try:
        return float(x)
    except ValueError:
        return float("nan")


def parse_pka(path):
    """Return list of dict, one per titratable group of the determinant section.

    keys: group, resnum, chain, pka, coupled(star), buried_pct, desolv_regular, desolv_re, sc_hb, bb_hb, coulomb,
          partners (list of (kind, energy, partner_label)), model_pka (from summary)
    """
    with open(path) as fh:
        lines = fh.read().split("\n")
    groups = []
    cur = None
    in_det = False
    in_sum = False
    summary = {}
    for ln in lines:
        if ln.startswith("SUMMARY OF THIS PREDICTION"):
            in_det = False
            in_sum = True
            continue
        if "DESOLVATION  EFFECTS" in ln:
            in_det = True
            continue
        if in_sum:
            tk = ln.split()
            if len(tk) >= 4 and tk[0] in GROUP_TOKENS and re.fullmatch(r"-?\d+", tk[1]) and len(tk[2]) == 1:
                summary[(tk[0], int(tk[1]), tk[2])] = (_f(tk[3]), _f(tk[4]))
            continue
        if not in_det:
            continue
        tk = ln.split()
        if not tk or tk[0] not in GROUP_TOKENS:
            continue
        if len(tk) >= 22 and tk[5] == "%":
            # first line of a group
            pka_s = tk[3]
            star = pka_s.endswith("*")
            pka = _f(pka_s.rstrip("*"))
            cur = dict(group=tk[0], resnum=int(tk[1]), chain=tk[2], pka=pka, coupled=star, buried_pct=int(tk[4]),
                       desolv_regular=_f(tk[6]), desolv_re=_f(tk[8]), sc_hb=0.0, bb_hb=0.0, coulomb=0.0, partners=[])
            groups.append(cur)
            rest = tk[10:]
        elif len(tk) >= 15 and cur is not None and tk[0] == cur["group"] and int(tk[1]) == cur["resnum"] and tk[2] == cur["chain"]:
            rest = tk[3:]
        else:
            continue
        # rest = sce scr scn scc  bbe bbr bbn bbc  ce cr cn cc
        for kind, off in (("sc_hb", 0), ("bb_hb", 4), ("coulomb", 8)):
            e = _f(rest[off])
            pr, pn, pc = rest[off + 1], rest[off + 2], rest[off + 3]
            if pr == "XXX":
                continue
            cur[kind] += e
            cur["partners"].append((kind, e, f"{pr}{pn}{pc}"))
    for g in groups:
        key = (g["group"], g["resnum"], g["chain"])
        g["model_pka"] = summary.get(key, (float("nan"), float("nan")))[1]
        g["summary_pka"] = summary.get(key, (float("nan"), float("nan")))[0]
    return groups


def top_partners(g, n=3, kinds=("coulomb", "sc_hb", "bb_hb")):
    ps = [p for p in g["partners"] if p[0] in kinds and abs(p[1]) >= 0.3]
    ps.sort(key=lambda p: -abs(p[1]))
    return ps[:n]


if __name__ == "__main__":
    import sys
    gs = parse_pka(sys.argv[1])
    print(len(gs), "groups")
    for g in gs[:5]:
        print(g)
