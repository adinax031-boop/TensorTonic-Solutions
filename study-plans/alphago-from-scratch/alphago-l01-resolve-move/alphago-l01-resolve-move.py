import numpy as np

def resolve_go_action(board, player, action, consecutive_passes, move_count):
    """
    Returns: the next board, player, captured count, pass count, move count, and terminal flag.
    """
    grid = np.asarray(board)
    size = grid.shape[0]
    next_move_count = move_count + 1
    move_cap = 2 * size * size

    if action == size * size:
        next_pass_count = consecutive_passes + 1
        terminal = next_pass_count >= 2 or next_move_count >= move_cap
        return grid.copy(), -player, 0, next_pass_count, next_move_count, terminal

    def spread(marks):
        grown = marks.copy()
        grown[1:] |= marks[:-1]
        grown[:-1] |= marks[1:]
        grown[:, 1:] |= marks[:, :-1]
        grown[:, :-1] |= marks[:, 1:]
        return grown

    def flood(seeds, allowed):
        reached = seeds & allowed
        while True:
            grown = spread(reached) & allowed
            if np.array_equal(grown, reached):
                return reached
            reached = grown

    result = grid.copy()
    placed = np.zeros(grid.shape, dtype=bool)
    placed[divmod(action, size)] = True
    result[placed] = player

    opponent = result == -player
    safe = flood(spread(result == 0), opponent)
    captured = flood(spread(placed), opponent & ~safe)
    result[captured] = 0

    terminal = next_move_count >= move_cap
    return result, -player, int(np.count_nonzero(captured)), 0, next_move_count, terminal
