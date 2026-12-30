"""三种方法共用的全图评测。F、R、HM 都用百分数表示。"""

import numpy as np


def pooled_metrics(predictions, forget, classes=None):
    """先合并同一侧的样本，再算准确率。classes 只筛选真值标签，预测类别不变。"""
    if classes is not None and not len(classes):
        return None  # γ=1 时没有未见类，不能把缺失值记作零分。

    correct = [0, 0]
    total = [0, 0]
    for domain, block in predictions.items():
        labels, preds = block["labels"], block["preds"]
        if labels.ndim != 1 or preds.shape != labels.shape or not labels.size:
            raise ValueError(f"Invalid predictions for {domain}")
        hits = preds == labels
        if classes is not None:
            hits = hits[np.isin(labels, classes)]
        side = 0 if domain in forget else 1
        correct[side] += int(hits.sum())
        total[side] += hits.size

    if not all(total):
        if classes is not None:
            return None
        raise ValueError("Evaluation needs images on both the forget and retain sides")
    f, r = (100 * n / size for n, size in zip(correct, total))
    # 表中 F 是遗忘域准确率，越小越好。参与调和平均的量是遗忘错误率 100 - F。
    error = 100 - f
    hm = 2 * error * r / (error + r) if error + r else 0.0
    return {"F": f, "R": r, "HM": hm}


def evaluate(predictions, forget, metrics):
    """复用一次推理的结果，按训练时选中的类别拆分 seen / unseen。"""
    metrics["pooled"] = pooled_metrics(predictions, forget)
    metrics["partitions"] = {
        "seen": pooled_metrics(predictions, forget, metrics["seen"]),
        "unseen": pooled_metrics(predictions, forget, metrics["heldout"]),
    }
