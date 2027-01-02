def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    # Write code here
    pass
    import math

def generate_anchors(
    feature_size: int,
    image_size: float,
    scales: list[float],
    aspect_ratios: list[float]
) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    anchors = []
    stride = image_size / feature_size

    # Precompute (width, height) pairs in order of scale, then aspect_ratio
    wh_pairs = []
    for scale in scales:
        for ratio in aspect_ratios:
            # Aspect ratio r = w / h, and area = scale^2
            w = scale * math.sqrt(ratio)
            h = scale / math.sqrt(ratio)
            wh_pairs.append((w, h))

    # Iterate in row-major order (y first, then x)
    for y in range(feature_size):
        cy = (y + 0.5) * stride
        for x in range(feature_size):
            cx = (x + 0.5) * stride
            for w, h in wh_pairs:
                x1 = cx - w / 2.0
                y1 = cy - h / 2.0
                x2 = cx + w / 2.0
                y2 = cy + h / 2.0
                anchors.append([x1, y1, x2, y2])

    return anchors
