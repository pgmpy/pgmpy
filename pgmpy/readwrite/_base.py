from __future__ import annotations

import os
from typing import Any

from skbase.base import BaseObject

from pgmpy.utils._warnings import _warn_external


class BaseReader(BaseObject):
    """
    Base class for all model file readers.

    Subclasses set the ``name`` tag to the name of their file format, load ``path`` or ``string`` in their constructor,
    and implement ``read``. Format-specific options are constructor arguments, stored under their own names.

    Parameters
    ----------
    path : str or os.PathLike, optional
        Path of the file to read.

    string : str, optional
        The file contents as a string.

    Exactly one of ``path`` and ``string`` must be specified.
    """

    _tags = {"object_type": "reader", "name": None}

    def __init__(self, path: str | os.PathLike | None = None, string: str | None = None):
        if (path is None) == (string is None):
            raise ValueError(f"{type(self).__name__}: specify exactly one of `path` or `string`.")
        self.path = path
        self.string = string
        super().__init__()

    def read(self) -> Any:
        """Returns the model read from the file or string."""
        raise NotImplementedError

    def get_model(self, state_name_type: type | None = None) -> Any:
        """Deprecated alias of ``read``."""
        name = type(self).__name__
        _warn_external(
            f"`{name}.get_model` is deprecated since v1.2.0 and will be removed in v2.0. Use `{name}.read` instead, "
            f"and pass `state_name_type` to the `{name}` constructor.",
            FutureWarning,
        )
        if state_name_type is not None:
            self.state_name_type = state_name_type
        return self.read()


class BaseWriter(BaseObject):
    """
    Base class for all model file writers.

    Subclasses set the tags ``name``, ``supported_graph_types``, ``capability:parameters`` and ``default_for``, and
    implement ``__str__``. Format-specific options are constructor arguments, stored under their own names. Writing a
    model with CPDs in a format that doesn't store parameters warns that the CPDs are not saved.

    Parameters
    ----------
    model : instance of a class in the ``supported_graph_types`` tag
        The model to write.
    """

    _tags = {
        "object_type": "writer",
        "name": None,
        "supported_graph_types": None,
        "capability:parameters": None,
        "default_for": None,
    }

    def __init__(self, model: Any):
        supported_graph_types = tuple(self.get_class_tag("supported_graph_types"))
        if not isinstance(model, supported_graph_types):
            supported = ", ".join(graph_type.__name__ for graph_type in supported_graph_types)
            raise TypeError(
                f"{type(self).__name__} supports only instances of {supported}. Got {type(model).__name__}."
            )
        self.model = model
        super().__init__()

    def __str__(self) -> str:
        raise NotImplementedError

    def write(self, filename: str | os.PathLike) -> None:
        """
        Writes the model to a file.

        Parameters
        ----------
        filename : str or os.PathLike
            Path of the file to write.
        """
        if not self.get_tag("capability:parameters") and getattr(self.model, "cpds", []):
            _warn_external(
                f"The {self.get_tag('name')} format stores only the graph structure, so the CPDs of the "
                f"{type(self.model).__name__} are not saved. Read the file with "
                f'`DAG.load(filename, filetype="{self.get_tag("name")}")`.',
                UserWarning,
            )
        with open(filename, "w", encoding="utf-8") as f:
            f.write(str(self))
