from typing import Tuple


def iou(
    boxA: Tuple[int, int, int, int],
    boxB: Tuple[int, int, int, int],
) -> float:
    """
    Intersection over Union (IoU) for boxes in (x, y, w, h) format.
    """

    if boxA is None or boxB is None:
        return 0.0

    xA, yA, wA, hA = boxA
    xB, yB, wB, hB = boxB

    xA2, yA2 = xA + wA, yA + hA
    xB2, yB2 = xB + wB, yB + hB

    inter_x1 = max(xA, xB)
    inter_y1 = max(yA, yB)
    inter_x2 = min(xA2, xB2)
    inter_y2 = min(yA2, yB2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    areaA = wA * hA
    areaB = wB * hB

    union = areaA + areaB - inter_area
    if union <= 0:
        return 0.0

    return inter_area / union
