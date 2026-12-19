import numpy as np

def autodiff_gradient_check(leaves: list, operations: list, output_id: str, h: float) -> tuple:
    """
    Returns a tuple of analytic gradients, numerical gradients, and maximum error.
    """
    pass
    
import numpy as np

def autodiff_gradient_check(leaves: list, operations: list, output_id: str, h: float) -> tuple:
    h = np.float64(h)

    leaf_values = {
        leaf["id"]: np.float64(leaf["value"])
        for leaf in leaves
    }

    ops = {op["id"]: op for op in operations}

    order = []
    visited = set()
    stack = [(output_id, False)]

    while stack:
        node, expanded = stack.pop()

        if node in visited:
            continue

        if expanded or node in leaf_values:
            visited.add(node)
            order.append(node)
        else:
            stack.append((node, True))
            for parent in reversed(ops[node]["parents"]):
                stack.append((parent, False))

    def forward(perturbed=None):
        values = {}

        for node in order:
            if node in leaf_values:
                values[node] = leaf_values[node]
                if node == perturbed:
                    values[node] += h
            else:
                op = ops[node]["op"]
                p = ops[node]["parents"]

                if op == "add":
                    values[node] = values[p[0]] + values[p[1]]
                elif op == "mul":
                    values[node] = values[p[0]] * values[p[1]]
                elif op == "tanh":
                    values[node] = np.tanh(values[p[0]])

        return values

    values = forward()
    base = values[output_id]

    grads = {
        node: np.float64(0.0)
        for node in order
    }

    grads[output_id] = np.float64(1.0)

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

    analytic = {}
    numerical = {}

    for leaf in leaves:
        node = leaf["id"]

        if node not in visited:
            continue

        analytic[node] = float(grads[node])

        perturbed = forward(node)[output_id]
        numerical[node] = float((perturbed - base) / h)

    max_error = max(
        (abs(analytic[node] - numerical[node])
         for node in analytic),
        default=0.0
    )

    return analytic, numerical, float(max_error)

