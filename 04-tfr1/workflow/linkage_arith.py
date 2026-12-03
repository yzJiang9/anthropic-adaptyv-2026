#!/usr/bin/env python3
"""Proton-linkage arithmetic for a pH 7.4 -> 6.0 window (pure python, no dependencies).

Source of every formula and every reference number: reports/ph_assay_playbook.md section 3 (3.1 equations, 3.2 ceilings and per-site values, 3.3 absolute bar).
tests/test_linkage_arith.py checks the functions against the numbers printed in that section.

LABEL: this is ARITHMETIC under stated assumptions (independent sites, assumed free-state and bound-state pKa). It is NOT a prediction of pKa, of affinity or of release.
The single-proton ceiling 10**1.4 (25.1x) is a THEORETICAL UPPER BOUND of the model; it is not an expected release. A site whose bound state never takes up a proton and whose
free pKa is 6.5 gives 3.70x, not 25x.

Convention (playbook 3.1): K is the association constant. For a site whose reference state is DEPROTONATED (His, Asp, Glu, Cys):
    K_app(pH) = K_dep * (1 + 10**(pKb - pH)) / (1 + 10**(pKf - pH))          pKf = pKa in the free partner, pKb = pKa in the complex
    fold weaker at the low pH = K_app(ph_hi) / K_app(ph_lo)
`pKb = None` (or -inf) means "the bound state never takes up a proton". For a site whose reference state is PROTONATED (Lys, Arg, Tyr, N-terminus):
    K_app(pH) = K_prot * (1 + 10**(pH - pKb)) / (1 + 10**(pH - pKf))
Independent sites multiply. A counter-acting site (pKb above pKf, binding gets tighter at low pH) has a fold below 1 and divides the product.
"""
from __future__ import annotations

import math

PH_HI, PH_LO = 7.4, 6.0
R_KCAL = 1.987204e-3          # kcal / (mol K)
T_STD = 298.15


def _g_deprot(pk_f: float, pk_b, ph: float) -> float:
    """K_app / K_dep at one pH for a deprotonated-reference site."""
    pk_b = -math.inf if pk_b is None else pk_b
    return (1.0 + 10.0 ** (pk_b - ph)) / (1.0 + 10.0 ** (pk_f - ph))


def _g_prot(pk_f: float, pk_b, ph: float) -> float:
    """K_app / K_prot at one pH for a protonated-reference site (pKb None = bound state never gives up its proton, i.e. pKb = +inf)."""
    if pk_b is None:
        pk_b = math.inf
    return (1.0 + 10.0 ** (ph - pk_b)) / (1.0 + 10.0 ** (ph - pk_f))


def window_ratio(pk_f: float, pk_b=None, ph_hi: float = PH_HI, ph_lo: float = PH_LO, reference: str = "deprotonated") -> float:
    """Fold by which one site makes the association constant smaller at ph_lo than at ph_hi (>1 = weaker at ph_lo)."""
    g = _g_deprot if reference == "deprotonated" else _g_prot
    if reference not in ("deprotonated", "protonated"):
        raise ValueError(reference)
    return g(pk_f, pk_b, ph_hi) / g(pk_f, pk_b, ph_lo)


def product(ratios) -> float:
    out = 1.0
    for r in ratios:
        out *= r
    return out


def ceiling(n: int = 1, ph_hi: float = PH_HI, ph_lo: float = PH_LO) -> float:
    """Theoretical upper bound for n coupled protons: 10**((ph_hi - ph_lo) * n). One proton: 25.12x. NOT an expected release."""
    return 10.0 ** ((ph_hi - ph_lo) * n)


def ddg_kcal(fold: float, temp: float = T_STD) -> float:
    """RT ln(fold) in kcal/mol."""
    return R_KCAL * temp * math.log(fold)


def protons_needed(target_fold: float, ph_hi: float = PH_HI, ph_lo: float = PH_LO) -> float:
    """Window-averaged number of coupled protons needed to reach target_fold: log10(target) / (ph_hi - ph_lo)."""
    return math.log10(target_fold) / (ph_hi - ph_lo)


def sites_needed(target_fold: float, pk_f: float, pk_b=None, max_n: int = 12) -> int | None:
    """Smallest n of identical independent sites with product >= target_fold, or None if not reached by max_n."""
    r = window_ratio(pk_f, pk_b)
    if r <= 1.0:
        return None
    for n in range(1, max_n + 1):
        if r ** n >= target_fold:
            return n
    return None


def abs_bar_ratio(rmax: float, rmin: float) -> float:
    """Playbook 3.3 / FU1 F36: KD_app(ph_lo) >= C_eff * (Rmax / Rmin - 1) is the absolute bar for 'no detectable binding' at top concentration C_eff."""
    return rmax / rmin - 1.0


def required_fold_for_bar(kd_hi_molar: float, cmax_molar: float, rmax: float, rmin: float) -> float:
    """Fold-drop needed from KD(ph_hi) to the absolute bar (scenario arithmetic, depends on the unknown assay details D7.2/D7.4)."""
    return cmax_molar * abs_bar_ratio(rmax, rmin) / kd_hi_molar


def site_range(pk_f_range=(6.3, 6.8), pk_b_range=(5.0, 5.8), reference: str = "deprotonated") -> dict:
    """Per-site fold under ASSUMED pKa ranges (playbook 6.3 template: free 6.3-6.8, bound 5.0-5.8). low = highest bound pKa with lowest free pKa; high = the opposite;
    central = midpoints; never_protonated_high = free pKa at the top of its range with a bound state that never takes up a proton (single-site upper scenario)."""
    f_lo, f_hi = pk_f_range
    b_lo, b_hi = pk_b_range
    return {
        "low": window_ratio(f_lo, b_hi, reference=reference),
        "central": window_ratio((f_lo + f_hi) / 2.0, (b_lo + b_hi) / 2.0, reference=reference),
        "high": window_ratio(f_hi, b_lo, reference=reference),
        "never_protonated_high": window_ratio(f_hi, None, reference=reference),
    }


def n_site_summary(n: int, pk_f_range=(6.3, 6.8), pk_b_range=(5.0, 5.8), stress: float = 1.0) -> dict:
    """Totals for n identical, independent, coherently coupled His-like sites: assumed range, +-`stress` pKa stress range, single-proton-bound ceiling, never-protonated scenario."""
    r = site_range(pk_f_range, pk_b_range)
    f_lo, f_hi = pk_f_range
    b_lo, b_hi = pk_b_range
    stress_low = window_ratio(f_lo - stress, b_hi + stress)
    stress_high = window_ratio(f_hi + stress, b_lo - stress)
    return {
        "n": n,
        "per_site": r,
        "total_low": r["low"] ** n,
        "total_central": r["central"] ** n,
        "total_high": r["high"] ** n,
        "total_never_protonated_high": r["never_protonated_high"] ** n,
        "stress_total_low": stress_low ** n,
        "stress_total_high": stress_high ** n,
        "ceiling": ceiling(n),
        "ceiling_ddg_kcal": ddg_kcal(ceiling(n)),
    }


def fmt_fold(x: float) -> str:
    """Compact fold formatting used in the cards (3 significant figures below 1000, thousands separator above)."""
    if x >= 1000:
        return f"{x:,.0f}x"
    if x >= 100:
        return f"{x:.0f}x"
    if x >= 10:
        return f"{x:.1f}x"
    return f"{x:.2f}x"


if __name__ == "__main__":
    for n in (1, 2, 3):
        print(n, fmt_fold(ceiling(n)), round(ddg_kcal(ceiling(n)), 2), {k: (fmt_fold(v) if isinstance(v, float) else v) for k, v in n_site_summary(n)["per_site"].items()})
