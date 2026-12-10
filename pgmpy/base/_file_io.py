from __future__ import annotations

import io
import os
from typing import Any

from skbase.lookup import all_objects


class _FileIOMixin:
    """
    Adds ``save`` and ``load`` methods to graphs and models, using the readers and writers in ``pgmpy.readwrite``.

    A file format is available to a class if the ``supported_graph_types`` tag of its writer has the class or one of
    its base classes.
    """

    @classmethod
    def _get_reader_writer(cls, filename: str | os.PathLike | io.IOBase, filetype: str | None) -> tuple[type, type]:
        from pgmpy.readwrite._base import BaseReader, BaseWriter

        # Step 1: Find the writers of the formats available to the class, and the classes they are the default for.
        writers = {}
        defaults = {}
        for writer in all_objects(object_types=BaseWriter, package_name="pgmpy.readwrite", return_names=False):
            if issubclass(cls, tuple(writer.get_class_tag("supported_graph_types"))):
                writers[writer.get_class_tag("name")] = writer
                defaults[writer.get_class_tag("default_for")] = writer.get_class_tag("name")

        # Step 2: Without a filetype, use the file extension if it is the name of a format, and otherwise the default
        #         format of the class or of its closest base class.
        if filetype is None and isinstance(filename, (str, os.PathLike)):
            extension = os.path.splitext(os.fspath(filename))[1][1:].lower()
            if extension in writers:
                filetype = extension
        if filetype is None:
            for base_class in cls.__mro__:
                if base_class in defaults:
                    filetype = defaults[base_class]
                    break

        if filetype not in writers:
            raise ValueError(
                f"{cls.__name__} doesn't support the file format {filetype!r}. Supported formats: {', '.join(writers)}."
            )

        # Step 3: Find the reader of the format.
        readers = all_objects(
            object_types=BaseReader, package_name="pgmpy.readwrite", filter_tags={"name": filetype}, return_names=False
        )
        return readers[0], writers[filetype]

    def save(self, filename: str | os.PathLike, filetype: str | None = None, **kwargs: Any) -> None:
        """
        Writes the graph or model to a file.

        Parameters
        ----------
        filename: str or os.PathLike
            The path along with the filename where to write the file.

        filetype: str (default: None)
            The format in which to write the graph or model. If None, the file extension gives the format if it is the
            name of one, such as ``model.bif``. Otherwise, the default format of the class is used:

            - ``DAG``: dagitty
            - ``DiscreteBayesianNetwork``: bif
            - ``LinearGaussianBayesianNetwork``: json
            - ``SEM``: lavaan

            dagitty and lavaan store only the graph structure, and warn that the CPDs of a model are not saved.

        kwargs: kwargs
            Additional arguments for the writer class of the format. Please refer to the writer class for details.

        Examples
        --------
        >>> from pgmpy.example_models import load_model
        >>> alarm = load_model("bnlearn/alarm")
        >>> alarm.save("alarm.bif")
        >>> alarm.save("alarm.xml", filetype="xmlbif")
        >>> from pgmpy.base import DAG
        >>> DAG([("X", "Y"), ("Z", "Y")], latents={"Z"}).save("graph.txt")
        """
        _, writer = self._get_reader_writer(filename, filetype)
        writer(self, **kwargs).write(filename)

    @classmethod
    def load(cls, filename: str | os.PathLike | io.IOBase, filetype: str | None = None, **kwargs: Any) -> Any:
        """
        Reads the graph or model from a file.

        Parameters
        ----------
        filename: str, os.PathLike or file-like object
            The path along with the filename of the file to read, or a file-like object with the file contents.

        filetype: str (default: None)
            The format of the file. If None, the file extension gives the format if it is the name of one, such as
            ``model.bif``. Otherwise, the default format of the class is used:

            - ``DAG``: dagitty
            - ``DiscreteBayesianNetwork``: bif
            - ``LinearGaussianBayesianNetwork``: json
            - ``SEM``: lavaan

        kwargs: kwargs
            Additional arguments for the reader class of the format. Please refer to the reader class for details.

        Returns
        -------
        instance of the calling class
            The graph or model in the file. Raises ``TypeError`` if the file holds a different class. Dagitty files
            hold a ``DAG``, or a ``LinearGaussianBayesianNetwork`` if the edges have ``beta`` coefficients, and
            lavaan files a ``DAG`` or a ``SEM``.

        Examples
        --------
        >>> from pgmpy.example_models import load_model
        >>> from pgmpy.models import DiscreteBayesianNetwork
        >>> alarm = load_model("bnlearn/alarm")
        >>> alarm.save("alarm.bif")
        >>> alarm_model = DiscreteBayesianNetwork.load("alarm.bif", state_name_type=str)
        >>> from pgmpy.base import DAG
        >>> DAG([("X", "Y"), ("Z", "Y")], latents={"Z"}).save("graph.txt")
        >>> DAG.load("graph.txt").latents
        {'Z'}
        """
        reader, _ = cls._get_reader_writer(filename, filetype)

        if isinstance(filename, (str, os.PathLike)):
            model = reader(path=filename, **kwargs).read()
        else:
            content = filename.read()
            if isinstance(content, bytes):
                content = content.decode("utf-8")
            model = reader(string=content, **kwargs).read()

        if not isinstance(model, cls):
            raise TypeError(
                f"Expected the file to contain a {cls.__name__}. Got a {type(model).__name__}. Read it with "
                f"`{type(model).__name__}.load` instead."
            )
        return model
