"""Single-node LOG1P for the GNN, with the student's expanded structural signatures."""
from functools import cached_property

import numpy as np

from lab4_core.network.graph import Graph, INPUTS, NODE_START


def executable_graph(nodes, roots):
    if any(op == 'LOG1P' for op, _, _ in nodes):
        return Log1pGraph(nodes, roots)
    return Graph(nodes, roots)


class Log1pGraph(Graph):
    @cached_property
    def expanded(self):
        """Expand for display and reference comparison only. Size uses the original DAG."""
        indices = {i: i for i in range(NODE_START)}
        nodes = []
        one = len(INPUTS) + 1
        for i, (op, a, b) in enumerate(self.nodes, NODE_START):
            a = indices[a]
            if op == 'LOG1P':
                nodes.append(('ADD', one, a))
                op, a = 'LOG', NODE_START + len(nodes) - 1
            nodes.append((op, a, indices[b] if b >= 0 else -1))
            indices[i] = NODE_START + len(nodes) - 1
        return Graph(tuple(nodes), tuple(indices[i] for i in self.roots))

    def signature_edges(self):
        return self.expanded.signature_edges()

    def formulas(self, output_names, weights=None, *, parameter_names=()):
        return self.expanded.formulas(output_names, weights, parameter_names=parameter_names)

    def design_result(self, table):
        # Evaluate each input transform once, then reuse the original linear-design evaluator.
        # Its source slots are fixed, so map each transformed column to an unused input slot.
        live = self.live()
        available = iter(i for i in range(len(INPUTS)) if i not in live)
        columns = np.full((len(table), len(INPUTS)), np.nan)
        width = min(table.shape[1], len(INPUTS))
        columns[:, :width] = table[:, :width]
        nodes = list(self.nodes)
        transformed = {}
        for i, (op, a, _) in enumerate(self.nodes, NODE_START):
            if i not in live or op != 'LOG1P':
                continue
            if not 0 <= a < len(INPUTS):
                raise ValueError('LOG1P expects an input variable')
            if a not in transformed:
                values = table[:, a]
                if not np.isfinite(values).all():
                    return None, f'Недоступный вход {INPUTS[a]}'
                if np.any(values <= -1):
                    return None, 'LOG1P вне области определения'
                # A 22-operation DAG uses at most 44 argument slots including these transforms.
                slot = next(available)
                columns[:, slot] = np.log1p(values)
                transformed[a] = slot
            nodes[i - NODE_START] = ('ID', transformed[a], -1)
        return Graph(tuple(nodes), self.roots).design_result(columns)
