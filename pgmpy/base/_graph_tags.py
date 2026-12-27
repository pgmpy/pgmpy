"""Shared skbase tags for pgmpy graph classes."""

from copy import deepcopy

from skbase.base import BaseObject

_GRAPH_TAG_ATTRIBUTES = {
    "supported_edge_types": "SUPPORTED_EDGE_TYPES",
    "supports_latents": "SUPPORTS_LATENTS",
    "supports_invisible_edges": "SUPPORTS_INVISIBLE_EDGES",
    "supports_parallel_edges": "SUPPORTS_PARALLEL_EDGES",
}


class _GraphTagMixin(BaseObject):
    """Provide tags for graph classes while preserving legacy class attributes."""

    _tags = {
        "object_type": "graph",
        "supported_edge_types": ["->"],
        "supports_latents": False,
        "supports_invisible_edges": False,
        "supports_parallel_edges": False,
    }

    def get_params(self, deep=True):
        """Return no estimator parameters; graph structure is mutable model state."""
        return {}

    def set_params(self, **params):
        """Reject estimator-style parameters, which graph classes do not define."""
        if params:
            raise ValueError(f"{type(self).__name__} has no settable parameters: {sorted(params)}.")
        return self

    def reset(self):
        """Keep graph structure intact; graph nodes and edges are input data, not fitted state."""
        return self

    def clone(self):
        """Return a deep copy that preserves the current graph state and concrete class."""
        return deepcopy(self)

    def __sklearn_clone__(self):
        """Return a state-preserving copy when cloned by scikit-learn."""
        return deepcopy(self)

    def __repr__(self) -> str:
        return object.__repr__(self)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        tags = dict(cls.__dict__.get("_tags", {}))
        for tag_name, attribute_name in _GRAPH_TAG_ATTRIBUTES.items():
            if attribute_name not in cls.__dict__:
                continue
            value = cls.__dict__[attribute_name]
            if tag_name == "supported_edge_types":
                value = sorted(value)
            tags[tag_name] = value
        if tags != cls.__dict__.get("_tags", {}):
            cls._tags = tags
