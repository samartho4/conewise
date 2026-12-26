import pytest
import torch

import conewise as cw
from conewise.viz import heatmap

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
