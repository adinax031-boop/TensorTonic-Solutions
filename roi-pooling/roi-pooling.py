import math

def roi_pool(feature_map: list, rois: list, output_size: int) -> list:
    """
    Returns a list of pooled grids.
    """
    # Write code here
    pass
    
def roi_pool(feature_map: list, rois: list, output_size: int) -> list:
    results = []
    S = output_size

    for x1, y1, x2, y2 in rois:
        H = y2 - y1
        W = x2 - x1

        pooled_grid = []

        for i in range(S):
            row = []

            h_start = y1 + (i * H) // S
            h_end = y1 + ((i + 1) * H) // S

            h_end = max(h_end, h_start + 1)

            for j in range(S):
                w_start = x1 + (j * W) // S
                w_end = x1 + ((j + 1) * W) // S

                w_end = max(w_end, w_start + 1)

                max_val = max(
                    feature_map[r][c]
                    for r in range(h_start, h_end)
                    for c in range(w_start, w_end)
                )

                row.append(max_val)

            pooled_grid.append(row)

        results.append(pooled_grid)

    return results
