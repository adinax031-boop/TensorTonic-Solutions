import numpy as np

def reverse_mode_autodiff(leaves: list, operations: list, output_id: str) -> tuple:
    """
    Returns a tuple of the float output and a leaf-ID-to-float-gradient dictionary.
    """
    pass

import numpy as np

def reverse_mode_autodiff(leaves: list, operations: list, output_id: str) -> tuple:
    leaf_values = {
        leaf["id"]: np.float64(leaf["value"])
        for leaf in leaves
    }

    ops = {op["id"]: op for op in operations}

    values = {}
    order = []
    stack = [(output_id, False)]

    # Forward pass
    while stack:
        node, expanded = stack.pop()

        if node in values:
            continue

        if node in leaf_values:
            values[node] = leaf_values[node]
            order.append(node)

        elif not expanded:
            stack.append((node, True))

            for parent in reversed(ops[node]["parents"]):
                stack.append((parent, False))

        else:
            op = ops[node]["op"]
            p = ops[node]["parents"]

            if op == "add":
                values[node] = values[p[0]] + values[p[1]]

            elif op == "mul":
                values[node] = values[p[0]] * values[p[1]]

            elif op == "tanh":
                values[node] = np.tanh(values[p[0]])

            order.append(node)

    # Initialize gradients
    grads = {
        node: np.float64(0.0)
        for node in order
    }

    grads[output_id] = np.float64(1.0)

    # Reverse pass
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
            t = values[node]
            grads[p[0]] += g * (1.0 - t * t)

    result = {
        leaf["id"]: float(grads[leaf["id"]])
        for leaf in leaves
        if leaf["id"] in grads
    }

    return float(values[output_id]), result
