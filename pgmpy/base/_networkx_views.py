"""NetworkX edge views for graphs with endpoint markers."""

from collections import UserDict

from networkx.classes.reportviews import MultiEdgeDataView, MultiEdgeView

_REVERSE_CIRCLE_KEYS = {"o-": "-o", "o>": "<o"}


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
        # A reverse key is needed only while both circle edges coexist.
        reverse = _REVERSE_CIRCLE_KEYS.get(key)
        if reverse in self.data:
            self.data[key] = self.data.pop(reverse)
        self._indices = {i: key if k == reverse else k for i, k in self._indices.items() if k != key}

    def __missing__(self, key):
        return self.data[self._indices[key]]

    def copy(self) -> "_EdgeKeyDict":
        """Copy the key map without allocating new aliases for existing edges."""
        result = type(self)()
        result.data = self.data.copy()
        result._indices = self._indices.copy()
        return result

    __copy__ = copy


class _EdgeDataView(MultiEdgeDataView):
    """Preserve NetworkX's node-first order when selecting incident edges."""

    def __iter__(self):
        if self._nbunch is not None:
            return super().__iter__()
        return (self._report(*edge) for edge in self._viewer._graph._iter_keyed_edges())


class _EdgeView(MultiEdgeView):
    """A live view of typed edges with distinct keys for parallel edges."""

    dataview = _EdgeDataView

    def __iter__(self):
        # Opposite circle edges share a canonical type but need distinct NetworkX keys.
        if self._graph.SUPPORTS_PARALLEL_EDGES and _REVERSE_CIRCLE_KEYS.keys() & self._graph.SUPPORTED_EDGE_TYPES:
            return (edge[:3] for edge in self._graph._iter_keyed_edges())
        return iter(self._graph.get_edges())

    def __len__(self):
        return self._graph.number_of_edges()

    def __eq__(self, other):
        if isinstance(other, list):
            return list(self) == other
        return super().__eq__(other)

    def __contains__(self, edge):
        if len(edge) == 2:
            return self._graph.has_edge(*edge)
        u, v, key = edge
        return super().__contains__(edge) and self._graph.has_edge(u, v, key)
