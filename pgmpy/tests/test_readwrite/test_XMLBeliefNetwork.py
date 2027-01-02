import io
import xml.etree.ElementTree as etree

import numpy as np
import numpy.testing as np_test
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from pgmpy import config
from pgmpy.factors.discrete import TabularCPD
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.readwrite import XMLBeliefNetwork

TEST_STRING = """<ANALYSISNOTEBOOK NAME="Notebook.Cancer Example From Neapolitan" ROOT="Cancer">
                       <BNMODEL NAME="Cancer">
                          <STATICPROPERTIES>
                             <FORMAT VALUE="MSR DTAS XML"/>
                             <VERSION VALUE="0.2"/>
                             <CREATOR VALUE="Microsoft Research DTAS"/>
                          </STATICPROPERTIES>
                          <VARIABLES>
                             <VAR NAME="a" TYPE="discrete" XPOS="13495" YPOS="10465">
                                <DESCRIPTION>(a) Metastatic Cancer</DESCRIPTION>
                                <STATENAME>Present</STATENAME>
                                <STATENAME>Absent</STATENAME>
                             </VAR>
                             <VAR NAME="b" TYPE="discrete" XPOS="11290" YPOS="11965">
                                <DESCRIPTION>(b) Serum Calcium Increase</DESCRIPTION>
                                <STATENAME>Present</STATENAME>
                                <STATENAME>Absent</STATENAME>
                             </VAR>
                             <VAR NAME="c" TYPE="discrete" XPOS="15250" YPOS="11935">
                                <DESCRIPTION>(c) Brain Tumor</DESCRIPTION>
                                <STATENAME>Present</STATENAME>
                                <STATENAME>Absent</STATENAME>
                             </VAR>
                             <VAR NAME="d" TYPE="discrete" XPOS="13960" YPOS="12985">
                                <DESCRIPTION>(d) Coma</DESCRIPTION>
                                <STATENAME>Present</STATENAME>
                                <STATENAME>Absent</STATENAME>
                             </VAR>
                             <VAR NAME="e" TYPE="discrete" XPOS="17305" YPOS="13240">
                                <DESCRIPTION>(e) Papilledema</DESCRIPTION>
                                <STATENAME>Present</STATENAME>
                                <STATENAME>Absent</STATENAME>
                             </VAR>
                             <VAR NAME="f" TYPE="discrete" XPOS="13440" YPOS="10489">
                                <DESCRIPTION>(f) Asthma</DESCRIPTION>
                                <STATENAME>Present</STATENAME>
                                <STATENAME>Absent</STATENAME>
                             </VAR>
                          </VARIABLES>
                          <STRUCTURE>
                             <ARC PARENT="a" CHILD="b"/>
                             <ARC PARENT="a" CHILD="c"/>
                             <ARC PARENT="b" CHILD="d"/>
                             <ARC PARENT="c" CHILD="d"/>
                             <ARC PARENT="c" CHILD="e"/>
                          </STRUCTURE>
                          <DISTRIBUTIONS>
                             <DIST TYPE="discrete">
                                <PRIVATE NAME="a"/>
                                <DPIS>
                                   <DPI> 0.2 0.8</DPI>
                                </DPIS>
                             </DIST>
                             <DIST TYPE="discrete">
                                <CONDSET>
                                   <CONDELEM NAME="a"/>
                                </CONDSET>
                                <PRIVATE NAME="b"/>
                                <DPIS>
                                   <DPI INDEXES=" 0 "> 0.8 0.2</DPI>
                                   <DPI INDEXES=" 1 "> 0.2 0.8</DPI>
                                </DPIS>
                             </DIST>
                             <DIST TYPE="discrete">
                                <CONDSET>
                                   <CONDELEM NAME="a"/>
                                </CONDSET>
                                <PRIVATE NAME="c"/>
                                <DPIS>
                                   <DPI INDEXES=" 0 "> 0.2 0.8</DPI>
                                   <DPI INDEXES=" 1 "> 0.05 0.95</DPI>
                                </DPIS>
                             </DIST>
                             <DIST TYPE="discrete">
                                <CONDSET>
                                   <CONDELEM NAME="b"/>
                                   <CONDELEM NAME="c"/>
                                </CONDSET>
                                <PRIVATE NAME="d"/>
                                <DPIS>
                                   <DPI INDEXES=" 0 0 "> 0.8 0.2</DPI>
                                   <DPI INDEXES=" 0 1 "> 0.9 0.1</DPI>
                                   <DPI INDEXES=" 1 0 "> 0.7 0.3</DPI>
                                   <DPI INDEXES=" 1 1 "> 0.05 0.95</DPI>
                                </DPIS>
                             </DIST>
                             <DIST TYPE="discrete">
                                <CONDSET>
                                   <CONDELEM NAME="c"/>
                                </CONDSET>
                                <PRIVATE NAME="e"/>
                                <DPIS>
                                   <DPI INDEXES=" 0 "> 0.8 0.2</DPI>
                                   <DPI INDEXES=" 1 "> 0.6 0.4</DPI>
                                </DPIS>
                             </DIST>
                             <DIST TYPE="discrete">
                                <PRIVATE NAME="f"/>
                                <DPIS>
                                   <DPI> 0.3 0.7</DPI>
                                </DPIS>
                             </DIST>
                          </DISTRIBUTIONS>
                       </BNMODEL>
                    </ANALYSISNOTEBOOK>"""


BACKEND_PARAMS = ["numpy"]
if _check_soft_dependencies("torch", severity="none"):
    BACKEND_PARAMS.append("torch")


@pytest.fixture(params=BACKEND_PARAMS, autouse=True)
def backend(request):
    prev_backend = config.get_backend()

    config.set_backend(request.param)
    yield request.param
    config.set_backend(prev_backend)


class TestXBNReader:
    @pytest.fixture
    def reader_string(self):
        return XMLBeliefNetwork.XBNReader(string=TEST_STRING)

    @pytest.fixture
    def reader_file(self):
        return XMLBeliefNetwork.XBNReader(path=io.StringIO(TEST_STRING))

    def test_init_exception(self):
        with pytest.raises(ValueError):
            XMLBeliefNetwork.XBNReader()

    def test_get_analysis_notebook(self, reader_string, reader_file):
        assert reader_string.get_analysisnotebook_values()["NAME"] == "Notebook.Cancer Example From Neapolitan"
        assert reader_string.get_analysisnotebook_values()["ROOT"] == "Cancer"
        assert reader_file.get_analysisnotebook_values()["NAME"] == "Notebook.Cancer Example From Neapolitan"
        assert reader_file.get_analysisnotebook_values()["ROOT"] == "Cancer"

    def test_get_bnmodel_name(self, reader_string, reader_file):
        assert reader_string.get_bnmodel_name() == "Cancer"
        assert reader_file.get_bnmodel_name() == "Cancer"

    def test_get_static_properties(self, reader_string, reader_file):
        properties = reader_string.get_static_properties()
        assert properties["FORMAT"] == "MSR DTAS XML"
        assert properties["VERSION"] == "0.2"
        assert properties["CREATOR"] == "Microsoft Research DTAS"
        properties = reader_file.get_static_properties()
        assert properties["FORMAT"] == "MSR DTAS XML"
        assert properties["VERSION"] == "0.2"
        assert properties["CREATOR"] == "Microsoft Research DTAS"

    def test_get_variables(self, reader_string, reader_file):
        assert sorted(list(reader_string.get_variables())) == ["a", "b", "c", "d", "e", "f"]
        assert sorted(list(reader_file.get_variables())) == ["a", "b", "c", "d", "e", "f"]
        assert reader_string.get_variables()["a"]["TYPE"] == "discrete"
        assert reader_string.get_variables()["a"]["XPOS"] == "13495"
        assert reader_string.get_variables()["a"]["YPOS"] == "10465"
        assert reader_string.get_variables()["a"]["DESCRIPTION"] == "(a) Metastatic Cancer"
        assert reader_string.get_variables()["a"]["STATES"] == ["Present", "Absent"]
        assert reader_file.get_variables()["a"]["TYPE"] == "discrete"
        assert reader_file.get_variables()["a"]["XPOS"] == "13495"
        assert reader_file.get_variables()["a"]["YPOS"] == "10465"
        assert reader_file.get_variables()["a"]["DESCRIPTION"] == "(a) Metastatic Cancer"
        assert reader_file.get_variables()["a"]["STATES"] == ["Present", "Absent"]

    def test_get_edges(self, reader_string, reader_file):
        assert reader_string.get_edges() == [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("c", "e")]
        assert reader_file.get_edges() == [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("c", "e")]

    def test_get_distribution(self, reader_string, reader_file):
        distribution = reader_string.get_distributions()
        assert distribution["a"]["TYPE"] == "discrete"
        assert distribution["b"]["CONDSET"] == ["a"]
        np_test.assert_array_equal(distribution["a"]["DPIS"], np.array([[0.2], [0.8]]))
        np_test.assert_array_equal(distribution["f"]["DPIS"], np.array([[0.3], [0.7]]))
        np_test.assert_array_equal(distribution["e"]["DPIS"], np.array([[0.8, 0.6], [0.2, 0.4]]))
        np_test.assert_array_equal(distribution["e"]["CARDINALITY"], np.array([2]))
        np_test.assert_array_equal(
            distribution["d"]["DPIS"],
            np.array([[0.8, 0.9, 0.7, 0.05], [0.2, 0.1, 0.3, 0.95]]),
        )
        np_test.assert_array_equal(distribution["b"]["DPIS"], np.array([[0.8, 0.2], [0.2, 0.8]]))
        np_test.assert_array_equal(distribution["d"]["CARDINALITY"], np.array([2, 2]))
        np_test.assert_array_equal(distribution["c"]["DPIS"], np.array([[0.2, 0.05], [0.8, 0.95]]))
        np_test.assert_array_equal(distribution["c"]["CARDINALITY"], np.array([2]))
        distribution = reader_file.get_distributions()
        assert distribution["a"]["TYPE"] == "discrete"
        assert distribution["b"]["CONDSET"] == ["a"]
        np_test.assert_array_equal(distribution["a"]["DPIS"], np.array([[0.2], [0.8]]))
        np_test.assert_array_equal(distribution["f"]["DPIS"], np.array([[0.3], [0.7]]))
        np_test.assert_array_equal(distribution["e"]["DPIS"], np.array([[0.8, 0.6], [0.2, 0.4]]))
        np_test.assert_array_equal(distribution["e"]["CARDINALITY"], np.array([2]))
        np_test.assert_array_equal(
            distribution["d"]["DPIS"],
            np.array([[0.8, 0.9, 0.7, 0.05], [0.2, 0.1, 0.3, 0.95]]),
        )
        np_test.assert_array_equal(distribution["d"]["CARDINALITY"], np.array([2, 2]))
        np_test.assert_array_equal(distribution["b"]["DPIS"], np.array([[0.8, 0.2], [0.2, 0.8]]))
        np_test.assert_array_equal(distribution["c"]["DPIS"], np.array([[0.2, 0.05], [0.8, 0.95]]))
        np_test.assert_array_equal(distribution["c"]["CARDINALITY"], np.array([2]))

    def test_read_preserves_state_names(self):
        model = DiscreteBayesianNetwork([("Rain", "Wet")])
        model.add_cpds(
            TabularCPD("Rain", 2, [[0.2], [0.8]], state_names={"Rain": ["yes", "no"]}),
            TabularCPD(
                "Wet",
                2,
                [[0.9, 0.1], [0.1, 0.9]],
                evidence=["Rain"],
                evidence_card=[2],
                state_names={"Rain": ["yes", "no"], "Wet": ["damp", "dry"]},
            ),
        )

        restored = XMLBeliefNetwork.XBNReader(string=str(XMLBeliefNetwork.XBNWriter(model))).read()

        assert restored.get_cpds("Rain").state_names == {"Rain": ["yes", "no"]}
        assert restored.get_cpds("Wet").state_names == {
            "Rain": ["yes", "no"],
            "Wet": ["damp", "dry"],
        }

    def test_read(self, reader_string, reader_file):
        model = reader_string.read()
        node_expected = {
            "c": {
                "STATES": ["Present", "Absent"],
                "DESCRIPTION": "(c) Brain Tumor",
                "YPOS": "11935",
                "XPOS": "15250",
                "TYPE": "discrete",
            },
            "a": {
                "STATES": ["Present", "Absent"],
                "DESCRIPTION": "(a) Metastatic Cancer",
                "YPOS": "10465",
                "XPOS": "13495",
                "TYPE": "discrete",
            },
            "b": {
                "STATES": ["Present", "Absent"],
                "DESCRIPTION": "(b) Serum Calcium Increase",
                "YPOS": "11965",
                "XPOS": "11290",
                "TYPE": "discrete",
            },
            "e": {
                "STATES": ["Present", "Absent"],
                "DESCRIPTION": "(e) Papilledema",
                "YPOS": "13240",
                "XPOS": "17305",
                "TYPE": "discrete",
            },
            "f": {
                "STATES": ["Present", "Absent"],
                "DESCRIPTION": "(f) Asthma",
                "YPOS": "10489",
                "XPOS": "13440",
                "TYPE": "discrete",
            },
            "d": {
                "STATES": ["Present", "Absent"],
                "DESCRIPTION": "(d) Coma",
                "YPOS": "12985",
                "XPOS": "13960",
                "TYPE": "discrete",
            },
        }
        cpds_expected = {
            "b": np.array([[0.8, 0.2], [0.2, 0.8]]),
            "e": np.array([[0.8, 0.6], [0.2, 0.4]]),
            "f": np.array([[0.3], [0.7]]),
            "c": np.array([[0.2, 0.05], [0.8, 0.95]]),
            "a": np.array([[0.2], [0.8]]),
            "d": np.array([[0.8, 0.9, 0.7, 0.05], [0.2, 0.1, 0.3, 0.95]]),
        }
        for cpd in model.get_cpds():
            np_test.assert_array_equal(cpd.get_values(), cpds_expected[cpd.variable])
        assert sorted(model.edges()) == sorted([("b", "d"), ("a", "b"), ("a", "c"), ("c", "d"), ("c", "e")])
        assert dict(model.nodes) == node_expected


class TestXBNWriter:
    @pytest.fixture
    def writer(self):
        nodes = {
            "c": {
                "STATES": ["Present", "Absent"],
                "DESCRIPTION": "(c) Brain Tumor",
                "YPOS": "11935",
                "XPOS": "15250",
                "TYPE": "discrete",
            },
            "a": {
                "STATES": ["Present", "Absent"],
                "DESCRIPTION": "(a) Metastatic Cancer",
                "YPOS": "10465",
                "XPOS": "13495",
                "TYPE": "discrete",
            },
            "b": {
                "STATES": ["Present", "Absent"],
                "DESCRIPTION": "(b) Serum Calcium Increase",
                "YPOS": "11965",
                "XPOS": "11290",
                "TYPE": "discrete",
            },
            "e": {
                "STATES": ["Present", "Absent"],
                "DESCRIPTION": "(e) Papilledema",
                "YPOS": "13240",
                "XPOS": "17305",
                "TYPE": "discrete",
            },
            "f": {
                "STATES": ["Present", "Absent"],
                "DESCRIPTION": "(f) Asthma",
                "YPOS": "10489",
                "XPOS": "13440",
                "TYPE": "discrete",
            },
            "d": {
                "STATES": ["Present", "Absent"],
                "DESCRIPTION": "(d) Coma",
                "YPOS": "12985",
                "XPOS": "13960",
                "TYPE": "discrete",
            },
        }
        model = DiscreteBayesianNetwork()
        model.add_nodes_from(["a", "b", "c", "d", "e", "f"])
        model.add_edges_from([("b", "d"), ("a", "b"), ("a", "c"), ("c", "d"), ("c", "e")])
        cpd_distribution = {
            "a": {"TYPE": "discrete", "DPIS": np.array([[0.2], [0.8]])},
            "e": {
                "TYPE": "discrete",
                "DPIS": np.array([[0.8, 0.6], [0.2, 0.4]]),
                "CONDSET": ["c"],
                "CARDINALITY": [2],
            },
            "f": {"TYPE": "discrete", "DPIS": np.array([[0.3], [0.7]])},
            "b": {
                "TYPE": "discrete",
                "DPIS": np.array([[0.8, 0.2], [0.2, 0.8]]),
                "CONDSET": ["a"],
                "CARDINALITY": [2],
            },
            "c": {
                "TYPE": "discrete",
                "DPIS": np.array([[0.2, 0.05], [0.8, 0.95]]),
                "CONDSET": ["a"],
                "CARDINALITY": [2],
            },
            "d": {
                "TYPE": "discrete",
                "DPIS": np.array([[0.8, 0.9, 0.7, 0.05], [0.2, 0.1, 0.3, 0.95]]),
                "CONDSET": ["b", "c"],
                "CARDINALITY": [2, 2],
            },
        }

        tabular_cpds = []
        for var, values in cpd_distribution.items():
            evidence = values["CONDSET"] if "CONDSET" in values else []
            cpd = values["DPIS"]
            evidence_card = values["CARDINALITY"] if "CARDINALITY" in values else []
            states = nodes[var]["STATES"]
            state_names = {var: states}
            for ev in evidence:
                state_names[ev] = nodes[ev]["STATES"]
            cpd = TabularCPD(
                var,
                len(states),
                cpd,
                evidence=evidence,
                evidence_card=evidence_card,
                state_names=state_names,
            )
            tabular_cpds.append(cpd)
        model.add_cpds(*tabular_cpds)

        for var, properties in nodes.items():
            model._node[var] = properties

        return XMLBeliefNetwork.XBNWriter(model=model)

    def test_file(self, writer):
        expected_xml = etree.XML(
            """<ANALYSISNOTEBOOK>
  <BNMODEL>
    <VARIABLES>
      <VAR NAME="a" TYPE="discrete" XPOS="13495" YPOS="10465">
        <DESCRIPTION DESCRIPTION="(a) Metastatic Cancer"/>
        <STATENAME>Present</STATENAME>
        <STATENAME>Absent</STATENAME>
      </VAR>
      <VAR NAME="b" TYPE="discrete" XPOS="11290" YPOS="11965">
        <DESCRIPTION DESCRIPTION="(b) Serum Calcium Increase"/>
        <STATENAME>Present</STATENAME>
        <STATENAME>Absent</STATENAME>
      </VAR>
      <VAR NAME="c" TYPE="discrete" XPOS="15250" YPOS="11935">
        <DESCRIPTION DESCRIPTION="(c) Brain Tumor"/>
        <STATENAME>Present</STATENAME>
        <STATENAME>Absent</STATENAME>
      </VAR>
      <VAR NAME="d" TYPE="discrete" XPOS="13960" YPOS="12985">
        <DESCRIPTION DESCRIPTION="(d) Coma"/>
        <STATENAME>Present</STATENAME>
        <STATENAME>Absent</STATENAME>
      </VAR>
      <VAR NAME="e" TYPE="discrete" XPOS="17305" YPOS="13240">
        <DESCRIPTION DESCRIPTION="(e) Papilledema"/>
        <STATENAME>Present</STATENAME>
        <STATENAME>Absent</STATENAME>
      </VAR>
      <VAR NAME="f" TYPE="discrete" XPOS="13440" YPOS="10489">
        <DESCRIPTION DESCRIPTION="(f) Asthma"/>
        <STATENAME>Present</STATENAME>
        <STATENAME>Absent</STATENAME>
      </VAR>
    </VARIABLES>
    <STRUCTURE>
      <ARC CHILD="b" PARENT="a"/>
      <ARC CHILD="c" PARENT="a"/>
      <ARC CHILD="d" PARENT="b"/>
      <ARC CHILD="d" PARENT="c"/>
      <ARC CHILD="e" PARENT="c"/>
    </STRUCTURE>
    <DISTRIBUTIONS>
      <DIST TYPE="discrete">
        <PRIVATE NAME="a"/>
        <DPIS>
          <DPI> 0.2 0.8 </DPI>
        </DPIS>
      </DIST>
      <DIST TYPE="discrete">
        <PRIVATE NAME="b"/>
        <DPIS>
          <DPI INDEXES=" 0 "> 0.8 0.2 </DPI>
          <DPI INDEXES=" 1 "> 0.2 0.8 </DPI>
        </DPIS>
        <CONDSET>
          <CONDELEM NAME="a"/>
        </CONDSET>
      </DIST>
      <DIST TYPE="discrete">
        <PRIVATE NAME="c"/>
        <DPIS>
          <DPI INDEXES=" 0 "> 0.2 0.8 </DPI>
          <DPI INDEXES=" 1 "> 0.05 0.95 </DPI>
        </DPIS>
        <CONDSET>
          <CONDELEM NAME="a"/>
        </CONDSET>
      </DIST>
      <DIST TYPE="discrete">
        <PRIVATE NAME="d"/>
        <DPIS>
          <DPI INDEXES=" 0 0 "> 0.8 0.2 </DPI>
          <DPI INDEXES=" 0 1 "> 0.9 0.1 </DPI>
          <DPI INDEXES=" 1 0 "> 0.7 0.3 </DPI>
          <DPI INDEXES=" 1 1 "> 0.05 0.95 </DPI>
        </DPIS>
        <CONDSET>
          <CONDELEM NAME="b"/>
          <CONDELEM NAME="c"/>
        </CONDSET>
      </DIST>
      <DIST TYPE="discrete">
        <PRIVATE NAME="e"/>
        <DPIS>
          <DPI INDEXES=" 0 "> 0.8 0.2 </DPI>
          <DPI INDEXES=" 1 "> 0.6 0.4 </DPI>
        </DPIS>
        <CONDSET>
          <CONDELEM NAME="c"/>
        </CONDSET>
      </DIST>
      <DIST TYPE="discrete">
        <PRIVATE NAME="f"/>
        <DPIS>
          <DPI> 0.3 0.7 </DPI>
        </DPIS>
      </DIST>
    </DISTRIBUTIONS>
  </BNMODEL>
</ANALYSISNOTEBOOK>"""
        )
        assert etree.canonicalize(writer.__str__()[:-1]) == etree.canonicalize(etree.tostring(expected_xml))
