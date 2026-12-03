"""Shared loader: pH mechanism states of ALL analysed designs = tables/ph_mechanism.tsv (quality track, research set v1) + tables/ph_mechanism_v2x.tsv (designs added later,
scripts/quality/ph_multiconf_v2x.py); the main table wins on duplicates. Returns a DataFrame indexed by design_id (empty if neither exists)."""
import os
import pandas as pd

PROJ = os.environ.get("TNF_PROJ", "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha")


def load_mechanism():
    fr = [pd.read_csv(f, sep="\t") for f in (f"{PROJ}/tables/ph_mechanism.tsv", f"{PROJ}/tables/ph_mechanism_v2x.tsv") if os.path.exists(f)]
    if not fr: return pd.DataFrame()
    m = pd.concat(fr, ignore_index=True).drop_duplicates("design_id", keep="first")        # main table first -> wins
    return m.set_index("design_id")
