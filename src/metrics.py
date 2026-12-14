"""Aggregate pixel counts before computing equally weighted patient scores."""

from collections import defaultdict

import numpy as np


def ratio(a, b):
    return float(a / b) if b else None


def scores(tp, fp, fn):
    return dict(
        tp=int(tp),
        fp=int(fp),
        fn=int(fn),
        dice=ratio(2 * tp, 2 * tp + fp + fn),
        iou=ratio(tp, tp + fp + fn),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
    )


def summarize(rows, pred, target):
    # A double empty has no overlap denominator. Count it separately.
    totals = defaultdict(lambda: np.zeros(3, np.int64))
    slices = []
    for r, p, t in zip(rows, pred, target, strict=True):
        tp = int(np.count_nonzero(p & t))
        counts = tp, int(p.sum()) - tp, int(t.sum()) - tp
        totals[r["patient"]] += counts
        slices.append(dict(id=r["id"], patient=r["patient"], slice=r["slice"], **scores(*counts)))
    patients = [dict(patient=k, **scores(*v)) for k, v in totals.items()]
    empty = [s for s in slices if s["tp"] + s["fn"] == 0]
    positive = [s for s in patients if s["tp"] + s["fn"] > 0]
    summary = dict(
        n=len(positive),
        empty_patients=len(patients) - len(positive),
        empty_patient_fp=sum(s["fp"] > 0 for s in patients if s["tp"] + s["fn"] == 0),
        empty=len(empty),
        correct_empty=sum(s["fp"] == 0 for s in empty),
        fpr_empty=ratio(sum(s["fp"] > 0 for s in empty), len(empty)),
        empty_fp_pixels=sum(s["fp"] for s in empty),
    )
    for key in ["dice", "iou", "precision", "recall"]:
        v = [s[key] for s in positive if s[key] is not None]
        summary[key] = ratio(sum(v), len(v))
        summary[key + "_n"] = len(v)
        if key in ("dice", "iou") and v:
            # Cohort box summaries use the same linear quantiles as the page.
            for suffix, value in zip(("q1", "median", "q3"), np.quantile(v, [0.25, 0.50, 0.75])):
                summary[key + "_" + suffix] = float(value)
    return summary, patients, slices
