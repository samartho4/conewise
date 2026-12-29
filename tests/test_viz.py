from xml.etree import ElementTree

import pytest
import torch

import conewise as cw
from conewise.viz import diagram, heatmap

from .models import tiny
from .test_engine import random_pair


def test_heatmap_is_escaped_and_complete():
    h = heatmap([[0.5, -1.0], [float("nan"), 0.0]], ["<b>", 1], ["x", '"q"'], row_name="layer", column_name="head")
    assert "<b>" not in h and "&lt;b&gt;" in h and "&quot;q&quot;" in h
    assert h.count("<td") == 4 and "-1.0000" in h


def test_grids_render():
    m = cw.Model(tiny("gpt2"))
    pair = random_pair(m.hf.config.vocab_size)
    g = m.patch(pair, "z")
    assert g.to_html().count("<td") == m.n_layers * m.n_heads and g._repr_html_() == g.to_html()
    assert m.patch(pair, "resid_pre", positions="all").to_html().count("<td") == m.n_layers
    cube = m.patch(pair, "z", positions="each")
    assert cube._repr_html_() is None
    with pytest.raises(ValueError, match="two axes"):
        cube.to_html()


def test_token_labels_only_where_prompts_agree():
    class Tok:
        def decode(self, ids):
            return f"t{ids[0]}"

    m = cw.Model(tiny("gpt2"))
    m.tokenizer = Tok()
    ids = torch.tensor([[1, 2, 3], [1, 5, 3]])
    assert m._token_labels(ids) == ["t1", None, "t3"]


def test_a_circuit_as_a_picture():
    edges = [("input", "m0", 2.0), ("m0", "a1.h2", -0.5), ("a1.h2", "m1", None), ("a1.h2", "logits", 1.0)]
    s = diagram(2, 3, edges, title="<b> & co", note="a note")
    root = ElementTree.fromstring(s)  # well-formed
    tag = "{http://www.w3.org/2000/svg}"
    lines = root.findall(f".//{tag}path")
    assert [p.find(f"{tag}title").text for p in lines] == [
        "a1.h2 to m1",
        "m0 to a1.h2: -0.500",
        "a1.h2 to logits: +1.000",
        "input to m0: +2.000",
    ]
    widths = [float(p.get("stroke-width")) for p in lines]
    assert widths[1:] == sorted(widths[1:]) and lines[1].get("stroke") != lines[2].get("stroke") == lines[3].get("stroke")
    words = [t.text for t in root.findall(f".//{tag}text")]
    assert words[:2] == ["<b> & co", "a note"] and {"input", "logits", "1.2", "MLP", "layer 0", "layer 1"} <= set(words)
    assert len(root.findall(f".//{tag}circle")) == 2 * 4  # one place for every head and MLP
    wide = diagram(32, 32, [("a31.h31", "logits", 1.0)])
    assert "31.31" not in wide and ">31<" in wide  # no room for the layer: the row says it
    for x in ElementTree.fromstring(wide).iter():
        assert (
            float(x.get("x", 0)) + float(x.get("width", "0").strip("%"))
            <= float(ElementTree.fromstring(wide).get("width")) + 100
        )


def test_circuits_show_themselves():
    m = cw.Model(tiny("gpt2"))
    g = torch.Generator().manual_seed(1)
    clean = torch.randint(3, 97, (12, 8), generator=g)
    corrupt = clean.roll(1, 0)
    c = m.circuit(m.pair(clean, corrupt, clean[:, 0], corrupt[:, 0]), 0.2, steps=1)
    assert c._repr_svg_() == c.to_svg(fluid=True) and "The 3 strongest are drawn" in c.to_svg(3)
    fixed, fluid = (ElementTree.fromstring(c.to_svg(fluid=f)) for f in (False, True))
    assert fixed.get("viewBox") == fluid.get("viewBox") == f"0 0 {fixed.get('width')} {fixed.get('height')}"
    assert fluid.get("width") == "100%" and fluid.get("height") is None
    assert c.to_svg(3).count("<path") <= 3 < c.to_svg().count("<path") and "strongest" not in c.to_svg()
    assert 'fill="#000001"' in c.to_svg(colours={"page": "#000001"})
