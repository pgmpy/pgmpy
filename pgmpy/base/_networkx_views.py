"""NetworkX edge views for graphs with endpoint markers."""

from collections import UserDict

from networkx.classes.reportviews import MultiEdgeDataView, MultiEdgeView


class _EdgeKeyDict(UserDict):
    """Store edges by type, keeping old integer keys as lookup aliases only."""

    def __init__(self):
        self._indices = {}
        super().__init__()

    def __setitem__(self, key, value):
        if key not in self.data:
            # Match MultiGraph.new_edge_key, including gaps left by removed edges.
            index = len(self)
            while index in self._indices:
                index += 1
            self._indices[index] = key
        self.data[key] = value

    def __delitem__(self, key):
        del self.data[key]
        self._indices = {i: k for i, k in self._indices.items() if k != key}

    def __missing__(self, key):
        return self.data[self._indices[key]]


class _EdgeDataView(MultiEdgeDataView):
    """Preserve NetworkX's node-first order when selecting incident edges."""

    def __iter__(self):
        if self._nbunch is not None:
            return super().__iter__()
        if self._data is False and not self.keys:
            return iter(self._viewer._graph.get_edges(data=False))
        return (self._report(u, v, key, self._adjdict[u][v][key]) for u, v, key in self._viewer)


class _EdgeView(MultiEdgeView):
    """A live NetworkX view with edges in pgmpy's canonical orientation."""

    dataview = _EdgeDataView

    def __iter__(self):
        return iter(self._graph.get_edges())

    def __len__(self):
        return self._graph.number_of_edges()

    def __eq__(self, other):
        if isinstance(other, list):
            return self._graph.get_edges() == other
        return super().__eq__(other)

    def __contains__(self, edge):
        if len(edge) == 2:
            return self._graph.has_edge(*edge)
        u, v, key = edge
        return super().__contains__(edge) and self._graph.has_edge(u, v, key)
