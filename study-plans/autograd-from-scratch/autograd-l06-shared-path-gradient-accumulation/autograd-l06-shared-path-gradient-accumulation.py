import numpy as np

def shared_path_gradient_accumulation(leaves: list, operations: list, output_id: str) -> dict:
    """
    Returns a dictionary of reachable leaf IDs and their float gradients.
    """
    pass
    import numpy as np

def shared_path_gradient_accumulation(leaves: list, operations: list, output_id: str) -> dict:
    values = {
        leaf["id"]: float(leaf["value"])
        for leaf in leaves
    }

    ops = {op["id"]: op for op in operations}
    visited = set()
    order = []
    stack = [(output_id, False)]

    while stack:
        node, expanded = stack.pop()

        if node in visited:
            continue

        if expanded or node not in ops:
            visited.add(node)
            order.append(node)
        else:
            stack.append((node, True))

            for parent in reversed(ops[node]["parents"]):
                if parent not in visited:
                    stack.append((parent, False))

    for node in order:
        if node not in ops:
            continue

        op = ops[node]["op"]
        p = ops[node]["parents"]

        if op == "add":
            values[node] = values[p[0]] + values[p[1]]

        elif op == "mul":
            values[node] = values[p[0]] * values[p[1]]

        elif op == "tanh":
            values[node] = float(np.tanh(values[p[0]]))

    grads = {node: 0.0 for node in order}
    grads[output_id] = 1.0

    for node in reversed(order):
        if node not in ops:
            continue

        op = ops[node]["op"]
        p = ops[node]["parents"]
        g = grads[node]

        if op == "add":
            grads[p[0]] += g
            grads[p[1]] += g

        elif op == "mul":
            grads[p[0]] += g * values[p[1]]
            grads[p[1]] += g * values[p[0]]

        elif op == "tanh":
            grads[p[0]] += g * (1.0 - values[node] ** 2)

    return {
        leaf["id"]: float(grads[leaf["id"]])
        for leaf in leaves
        if leaf["id"] in visited
    }
