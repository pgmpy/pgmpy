from .BIF import BIFReader, BIFWriter
from .dagitty import DagittyReader, DagittyWriter
from .lavaan import LavaanReader, LavaanWriter
from .LGBNJSON import LGBNJSONReader, LGBNJSONWriter
from .NET import NETReader, NETWriter
from .PomdpX import PomdpXReader, PomdpXWriter
from .UAI import UAIReader, UAIWriter
from .XDSL import XDSLReader, XDSLWriter
from .XMLBeliefNetwork import XBNReader, XBNWriter
from .XMLBIF import XMLBIFReader, XMLBIFWriter

# Formats available to the `save` and `load` methods of graphs and models: format_name -> (Reader, Writer). The first
# format whose writer supports a class is that class's default format.
FORMATS = {
    "bif": (BIFReader, BIFWriter),
    "net": (NETReader, NETWriter),
    "uai": (UAIReader, UAIWriter),
    "xmlbif": (XMLBIFReader, XMLBIFWriter),
    "xdsl": (XDSLReader, XDSLWriter),
    "xbn": (XBNReader, XBNWriter),
    "json": (LGBNJSONReader, LGBNJSONWriter),
    "dagitty": (DagittyReader, DagittyWriter),
    "lavaan": (LavaanReader, LavaanWriter),
}

__all__ = [
    "DagittyReader",
    "DagittyWriter",
    "LavaanReader",
    "LavaanWriter",
    "XMLBIFReader",
    "XMLBIFWriter",
    "XBNReader",
    "XBNWriter",
    "XDSLReader",
    "XDSLWriter",
    "PomdpXReader",
    "PomdpXWriter",
    "UAIReader",
    "UAIWriter",
    "BIFReader",
    "BIFWriter",
    "NETReader",
    "NETWriter",
    "LGBNJSONReader",
    "LGBNJSONWriter",
    "FORMATS",
]
