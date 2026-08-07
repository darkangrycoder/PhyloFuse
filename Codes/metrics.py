"""
metrics.py
==========
Classification metrics generalized across any taxonomy level (kingdom
through specific_epithet).
"""
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                              roc_auc_score, top_k_accuracy_score)


def compute_metrics(y_true, y_pred, level_name, y_scores=None):
    """When y_scores (softmax probabilities, shape [N, n_classes]) is
    provided, adds top-1/top-3/top-5 and macro-average AUC (one-vs-rest).
    top-k is skipped for k >= n_classes (e.g. top-3/5 are meaningless for
    kingdom's 3 classes). AUC is skipped if it can't be computed (e.g. a
    class missing from this batch) rather than crashing the whole eval pass.
    """
    acc = accuracy_score(y_true, y_pred) * 100
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    d = dict(level=level_name, acc=acc,
              prec_mac=pm * 100, rec_mac=rm * 100, f1_mac=fm * 100,
              prec_wt=pw * 100, rec_wt=rw * 100, f1_wt=fw * 100)

    if y_scores is not None:
        n_cls = y_scores.shape[1]
        d["top1"] = top_k_accuracy_score(y_true, y_scores, k=1, labels=list(range(n_cls))) * 100
        for k in (3, 5):
            if n_cls > k:
                try:
                    d[f"top{k}"] = top_k_accuracy_score(y_true, y_scores, k=k,
                                                         labels=list(range(n_cls))) * 100
                except Exception:
                    pass
        try:
            if n_cls == 2:
                d["auc"] = roc_auc_score(y_true, y_scores[:, 1]) * 100
            else:
                d["auc"] = roc_auc_score(y_true, y_scores, multi_class="ovr",
                                          average="macro", labels=list(range(n_cls))) * 100
        except Exception:
            pass  # e.g. a class with zero positive samples in this split
    return d


def print_metrics_table(rows):
    print(f"\n  {'Level':<17}{'Acc':>7}{'Top1':>7}{'Top3':>7}{'Top5':>7}{'AUC':>7}"
          f"{'P-mac':>7}{'R-mac':>7}{'F1-mac':>7}{'F1-wt':>7}")
    print("  " + "─" * 98)
    for r in rows:
        t1 = f"{r.get('top1', 0):>7.2f}" if "top1" in r else "    —  "
        t3 = f"{r.get('top3', 0):>7.2f}" if "top3" in r else "    —  "
        t5 = f"{r.get('top5', 0):>7.2f}" if "top5" in r else "    —  "
        au = f"{r.get('auc', 0):>7.2f}" if "auc" in r else "    —  "
        print(f"  {r['level']:<17}{r['acc']:>7.2f}{t1}{t3}{t5}{au}{r['prec_mac']:>7.2f}"
              f"{r['rec_mac']:>7.2f}{r['f1_mac']:>7.2f}{r['f1_wt']:>7.2f}")
