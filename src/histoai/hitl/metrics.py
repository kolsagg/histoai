"""Instance-segmentation metrics against corrected ground truth."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from skimage.segmentation import relabel_sequential


def iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(n_gt, n_pred) IoU of every label pair; labels are relabelled sequentially first."""
    g, p = (relabel_sequential(x.astype(np.int64))[0].ravel() for x in (gt, pred))
    ng, npred = int(g.max()), int(p.max())
    inter = coo_matrix((np.ones_like(g), (g, p)), shape=(ng + 1, npred + 1)).toarray()[1:, 1:]
    ag = np.bincount(g, minlength=ng + 1)[1:]
    ap = np.bincount(p, minlength=npred + 1)[1:]
    union = ag[:, None] + ap[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def match_instances(gt: np.ndarray, pred: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Optimal one-to-one matching (Hungarian on IoU); a match needs IoU >= threshold.

    Returns TP/FP/FN, precision, recall, F1, mean IoU of matches, foreground pixel IoU, and the
    CSA error: relative difference of mean object area (pred vs gt, all objects) and the mean
    per-object relative area error over matches.
    """
    gt, pred = (relabel_sequential(x.astype(np.int64))[0] for x in (gt, pred))
    iou = iou_matrix(gt, pred)
    ng, npred = iou.shape
    if ng and npred:
        r, c = linear_sum_assignment(-iou)
        keep = iou[r, c] >= threshold
        r, c = r[keep], c[keep]
    else:
        r = c = np.array([], int)
    tp = len(r)
    fp, fn = npred - tp, ng - tp
    prec = tp / npred if npred else float("nan")
    rec = tp / ng if ng else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else float("nan")
    fg_g, fg_p = gt > 0, pred > 0
    union = (fg_g | fg_p).sum()
    ag = np.bincount(gt.ravel(), minlength=ng + 1)[1:].astype(float)
    ap = np.bincount(pred.ravel(), minlength=npred + 1)[1:].astype(float)
    mean_area_err = (ap.mean() / ag.mean() - 1) if ng and npred else float("nan")
    matched_err = float(np.mean(np.abs(ap[c] / ag[r] - 1))) if tp else float("nan")
    return {"n_gt": ng, "n_pred": npred, "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1,
            "mean_matched_iou": float(iou[r, c].mean()) if tp else float("nan"),
            "pixel_iou": float((fg_g & fg_p).sum() / union) if union else float("nan"),
            "mean_area_rel_err": float(mean_area_err), "matched_area_abs_rel_err": matched_err}


def summarise(per_crop: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool counts over crops (micro-averaged F1) and average the rest."""
    tp = sum(m["tp"] for m in per_crop)
    fp = sum(m["fp"] for m in per_crop)
    fn = sum(m["fn"] for m in per_crop)
    def mean(k: str) -> float:
        v = [m[k] for m in per_crop if np.isfinite(m[k])]
        return float(np.mean(v)) if v else float("nan")
    return {"n_crops": len(per_crop), "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan"),
            "mean_matched_iou": mean("mean_matched_iou"), "pixel_iou": mean("pixel_iou"),
            "csa_rel_err": mean("mean_area_rel_err"),
            "csa_abs_rel_err": float(np.mean([abs(m["mean_area_rel_err"]) for m in per_crop
                                              if np.isfinite(m["mean_area_rel_err"])] or [np.nan])),
            "matched_area_abs_rel_err": mean("matched_area_abs_rel_err")}
