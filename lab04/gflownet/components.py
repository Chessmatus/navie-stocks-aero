"""Per-equation GFlowNet on a shared dictionary of weighted components."""
import argparse
from functools import cached_property

import numpy as np

from .gnn import GraphPolicy
from .per_equation import train
from .policy import GraphState
from .protocol import RESULTS, cases
from lab4_core.network.graph import Graph, INPUTS, NODE_START

DEST = RESULTS/'additive_components'
NAMES = ('x', 'y', 'x²', 'xy', 'y²', 'log(1+x)', 'log(1+y)', 'x/(1+x²)', 'y/(1+x²)')
D = len(NAMES)
# Column IDs in the expanded expression. The reference is used only in the criterion and metrics.
SUPPORT = {
    'square': (2,), 'square_y': (1, 2), 'square_difference_log': (2, 3, 4, 6),
    'rational_sum': (7, 8), 'product': (3,), 'square_difference': (2, 3, 4),
}


def features(table):
    x, y = (table[:, INPUTS.index(key)] for key in ('x', 'y'))
    return np.column_stack((x, y, x*x, x*y, y*y, np.log1p(x), np.log1p(y),
                            x/(1+x*x), y/(1+x*x)))


def canonical_graph(terms):
    nodes = [('SCALE', j, D+j) for j in sorted(terms)]
    root = NODE_START
    for i in range(1, len(nodes)):
        nodes.append(('ADD', root, NODE_START+i))
        root = NODE_START + len(nodes)-1
    return Graph(tuple(nodes), (root,))


class ComponentGraph(Graph):
    @cached_property
    def terms(self):
        return tuple(sorted(a for op, a, _ in self.nodes if op == 'SCALE'))

    def matrix(self, output_names, *, live_only=True, parameter_names=()):
        matrix, labels = super().matrix(output_names, live_only=live_only)
        ids = sorted(self.live()) if live_only else range(NODE_START + len(self.nodes))
        for row, i in enumerate(ids):
            if i < D:
                labels[row] = NAMES[i]
            elif i < 2*D:
                labels[row] = f'θ{i-D+1}'
        return matrix, labels

    def design_result(self, table):
        basis = features(table)[:, self.terms]
        if not np.isfinite(basis).all():
            return None, 'Компонента вне области определения'
        return (np.zeros((len(table),1)), basis[:,None,:], self.terms), None

    def signature_edges(self):
        # Fixed sum order makes (u+v)+w and u+(v+w) the same statistical model.
        return canonical_graph(self.terms).signature_edges()

    def formulas(self, output_names, weights=None, *, parameter_names=()):
        terms = [f'({weights[j]:.8g})·{NAMES[j]}' if weights is not None
                 else f'θ{j+1}·{NAMES[j]}' for j in self.terms]
        return [f"{output_names[0]} = " + ' + '.join(terms)]


class ComponentState(GraphState):
    graph_factory = ComponentGraph

    def __init__(self, case, limit, **options):
        super().__init__(case, limit, **options)
        self.sources = list(range(D))
        self.weights = list(range(D, 2*D))
        self.keys = self.sources + self.weights
        self.dependent = set(self.weights)

    def legal(self):
        masks = {}
        n = len(self.keys)
        index = {k:i for i,k in enumerate(self.keys)}
        free = sorted(index[k] for k in self.sinks)
        # Reserve one ADD per merge still required after creating a new branch.
        if len(self.nodes) + 1 + len(free) <= self.limit:
            scale = np.zeros((n,n), dtype=bool)
            for j in range(D):
                if ('SCALE', j, D+j) not in self.arguments:
                    scale[index[j],index[D+j]] = True
            if scale.any():
                masks['SCALE'] = scale
        if len(free) >= 2:
            add = np.zeros((n,n), dtype=bool)
            for k,i in enumerate(free):
                add[i,free[k+1:]] = True
            masks['ADD'] = add
        return masks


class ComponentPolicy(GraphPolicy):
    operations = ('SCALE', 'ADD', 'STOP')
    state_type = ComponentState


def tasks():
    result = []
    for case in cases()[1]:
        terms = SUPPORT[case['name'].removeprefix('synthetic_holdout_')]
        graph = canonical_graph(terms)
        result.append(dict(case, reference=ComponentGraph(graph.nodes, graph.roots),
                           parameter_names=tuple(f'θ{i+1}' for i in range(D))))
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weight', choices=(.002,.02,.2), type=float)
    parser.add_argument('case_index', choices=range(6), type=int)
    args = parser.parse_args()
    train('j', args.case_index, ComponentPolicy, DEST/str(args.weight),
          edge_weight=args.weight, task=tasks()[args.case_index])
