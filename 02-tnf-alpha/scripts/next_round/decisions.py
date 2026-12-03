"""Curated decision text of round next_round_20261010 (coordinator).  Every sentence points at a file in reports/next_round_20261010/ or tables/nr_*.tsv; numbers here are copied
from those files and re-checked by build_decision_table.py only where they are columns of the table.  Vocabulary: 'formal improvement' (pre-registered criterion), 'exploratory
change' (A6), 'function not experimentally established' (all pH 6.0 / mouse / affinity statements).  No sentence says that a design is a pH switch or meets the competition criterion."""

FOCUS = ["tnf_db5e518eb906", "tnf_ce93a0f593a3", "tnf_7c24a9f4c502", "tnf_d966d65a9354", "tnf_53fc93d7102e", "tnf_710d8f6b6048", "tnf_ae570f7172a3", "tnf_6f7731a6dde0", "tnf_ce86350da214"]

DECISIONS = {
    "tnf_db5e518eb906": dict(
        role="parent of 710 (d36 branch with E8Q)",
        group='pH research candidate; strongest leave-one-cluster-out result in this comparison.',
        allowed="yes (8/8 gates pass, novelty L3, class positive_multisource under the main protocol); cap-hidden in the published P list (within-family rank 4)",
        reason=('Six of eight leave-one-cluster-out analyses retained the positive class. Only two of four alternative protocols did.'),
        weakest=('Apo and alternative assignment results were unstable. Mouse predictions are uncalibrated.'),
        overturn=('An independent estimate or an assay contradicting the proposed pH dependence would overturn this classification.')),
    "tnf_ce93a0f593a3": dict(
        role="focus: ce86 + A6H (independent backbone)",
        group='Cross-species compatibility candidate from a distinct backbone.',
        allowed="yes (8/8 gates pass, novelty L3, class unstable_or_unresolved; displayed in both published lists)",
        reason=('Both predictors converged for human and mouse. The paired comparison improved in seven of eight cases but missed the preregistered threshold.'),
        weakest=('The absolute pH estimate was negative or unresolved. Mouse scores lack experimental calibration.'),
        overturn=('Retention of binding at acidic pH or lack of measured mouse binding would contradict the respective hypotheses.')),
    "tnf_d966d65a9354": dict(
        role="focus: 53fc + K37R",
        group='pH research candidate with no distinguishable gain over its parent.',
        allowed="yes (8/8 gates pass, novelty L3); cap-hidden in the published P list (within-family rank 6)",
        reason=('The apo comparison retained a positive label, while the paired difference from the parent was small.'),
        weakest=('The primary label sits at the cutoff and depends on the structure preparation and assignment.'),
        overturn='Alternative assignments can remove the label. Binding and pH dependence require experimental confirmation.'),
    "tnf_53fc93d7102e": dict(
        role="parent of d966 / 7c24",
        group='Parent reference for the d36 family.',
        allowed="yes (8/8 gates pass, novelty L3); displayed in the published P list (rank 2)",
        reason=('The primary model was positive. The estimated effect changed with the free-state model.'),
        weakest=('Only one of eight leave-one-cluster-out runs retained the label.'),
        overturn='A drop in paired-class agreement below 0.75 or contradictory binding measurements would invalidate the label.'),
    "tnf_710d8f6b6048": dict(
        role="focus: db5 + K37R + A38H",
        group='Backup member of the d36 family.',
        allowed="yes (8/8 gates pass, novelty L3); cap-hidden in the published P list (within-family rank 5)",
        reason=('The paired difference from the parent included zero in its confidence interval. Neither formal nor exploratory improvement was established.'),
        weakest=('Several classification quantities are at their thresholds.'),
        overturn='Independent evidence against the assigned contribution would invalidate the model interpretation.'),
    "tnf_7c24a9f4c502": dict(
        role="mechanism reference: 53fc + I10H (second site)",
        group='Mechanism reference with limited mouse support.',
        allowed="yes (8/8 gates pass, listed, P rank 1); ranked 3rd for proxy robustness (positive under all three chain assignments and the ESMFold stress test); not a headline because structural mouse-compatibility readouts are low in both (uncalibrated) predictors",
        reason=('This case had a high pH proxy value and supported a distinct model interpretation.'),
        weakest='Both mouse predictors gave low scores and lack experimental calibration. The apo result was unstable.',
        overturn='An independent measurement inconsistent with the proposed contribution would challenge the interpretation.'),
    "tnf_ae570f7172a3": dict(
        role="second eligible member of the independent ce86 backbone: ce86 + T7H (reviewed at table level only)",
        group='Backup candidate from an independent backbone.',
        allowed="yes (8/8 gates pass, novelty L3, class unstable_or_unresolved; listed in the published P and X lists)",
        reason=('Eligibility was reviewed from the stored tables.'),
        weakest=('The extended sensitivity analysis did not include this candidate.'),
        overturn='The available evidence is insufficient for a mechanistic conclusion.'),
    "tnf_6f7731a6dde0": dict(
        role="compatibility reference (not pH qualified)",
        group='Cross-species compatibility reference.',
        allowed="yes as a human+mouse structural-compatibility backup (8/8 gates pass; displayed in the published X list); NOT a pH candidate (class unstable_or_unresolved, no binder His switch: I10E/H11E replaced the switch by the reverse acid binder:E11)",
        reason=('Human and mouse structural predictions supported its use as a comparison.'),
        weakest='The primary analysis gave no positive pH mechanism. The result was sensitive to preparation.',
        overturn='Lack of measured human or mouse binding would contradict the compatibility interpretation.'),
    "tnf_ce86350da214": dict(
        role="parent of ce93 (independent backbone)",
        group='Parent control.',
        allowed="no for the draft CSV (class negative_persistent: the project excludes class 3 from research candidates); kept only as the parent control of ce93",
        reason=('The calculated contributions gave a negative pH estimate.'),
        weakest='The model predicted stronger binding at acidic pH.',
        overturn='No candidate claim was made for this control.'),
}
