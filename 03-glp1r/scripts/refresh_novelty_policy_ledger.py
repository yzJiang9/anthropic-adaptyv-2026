"""Refresh both ranking views after the competition-policy evidence migration."""
import json

from glp1r_design import paths, rank
from glp1r_design.schemas import Layout


class AutopilotLayout(Layout):
    @property
    def ledger(self):
        return paths.LEDGER / "rank_autopilot"


if __name__ == "__main__":
    # Uses the standard single-writer ledger merge and current ranking config.
    # No export, generation, prediction or search jobs are launched here.
    result = rank.run_ranking(mode_requested="mechanism_hypothesis", force_hypothesis=True)
    rank.write_ranking(AutopilotLayout(paths.ROOT), result)
    print(json.dumps(result.report["counts"], default=str), flush=True)
