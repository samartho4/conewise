"""Keep a circuit, share it on the Hugging Face Hub, open one that somebody else shared.

A shared circuit is a small repository: ``circuit.pt``, in the file format of the Mechanistic Interpretability
Benchmark so that other tools read it too, and a page that says what was found and how well it works.  Opening a
circuit never runs code from it: the file holds numbers and text, and nothing else is accepted.
"""

from __future__ import annotations

import html
import json
import math
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

import torch

from ._names import plural
from .edges import EdgeLayout

if TYPE_CHECKING:
    from .circuits import Circuit

FILE = "circuit.pt"
HOME = "https://github.com/samartho4/conewise"
KEYS = {"cfg", "src_nodes", "dst_nodes", "edges_scores", "edges_in_graph"}


# --------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------
def edge_file(mask: torch.Tensor, scores: torch.Tensor, layout: EdgeLayout, d_model: int) -> dict[str, Any]:
    """The contents of an edge file as ``eap.graph.Graph.from_pt`` reads it."""
    nodes = mask.any(1)
    nodes[0] = True
    cfg = {"n_layers": layout.n_layers, "n_heads": layout.n_heads, "parallel_attn_mlp": layout.parallel, "d_model": d_model}
    return {
        "cfg": cfg,
        "src_nodes": layout.src_names,
        "dst_nodes": layout.dst_names,
        "edges_scores": scores.float(),
        "edges_in_graph": mask.bool(),
        "nodes_in_graph": nodes,
    }


def save(circuit: Circuit, folder: Union[str, Path], title: str = "", repo_id: str = "") -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = edge_file(circuit.mask, circuit.effect, circuit.layout, circuit.d_model)
    fields = ("faithfulness", "prompts", "held_out", "model", "examples")
    data["about"] = json.dumps({"title": title} | {k: getattr(circuit, k) for k in fields})
    torch.save(data, folder / FILE)
    (folder / "README.md").write_text(page(circuit, title, repo_id), encoding="utf-8")
    return folder


def load(source: Union[str, Path], file: Optional[str] = None, revision: Optional[str] = None) -> Circuit:
    from .circuits import Circuit

    path = Path(source)
    if path.is_dir():
        path = path / (file or FILE)
    elif not path.is_file():
        path = _download(str(source), file or FILE, revision)
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
        cfg, mask = data["cfg"], data["edges_in_graph"].bool()
        layout = EdgeLayout(int(cfg["n_layers"]), int(cfg["n_heads"]), bool(cfg["parallel_attn_mlp"]))
        known = list(data["src_nodes"]) == layout.src_names and list(data["dst_nodes"]) == layout.dst_names
        if not known or mask.shape != layout.real.shape or data["edges_scores"].shape != mask.shape:
            raise ValueError("its nodes are not those of its model")
    except Exception as e:
        raise ValueError(f"{path} is not a circuit that conewise can read: {e}") from e
    mask = mask & layout.real
    about = json.loads(data["about"]) if isinstance(data.get("about"), str) else {}
    if not about.get("prompts"):  # a file of the benchmark: its scores can mean anything
        return Circuit(mask, torch.zeros(mask.shape), layout, math.nan, 0, None, d_model=int(cfg.get("d_model", 0)))
    return Circuit(
        mask, data["edges_scores"].float(), layout, float(about["faithfulness"]), int(about["prompts"]),
        about.get("held_out"), str(about.get("model", "")), int(cfg.get("d_model", 0)), list(about.get("examples", [])),
    )  # fmt: skip


def _download(repo_id: str, file: str, revision: Optional[str]) -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, HFValidationError, RepositoryNotFoundError, RevisionNotFoundError

    try:
        return Path(hf_hub_download(repo_id, file, revision=revision))
    except (EntryNotFoundError, HFValidationError, RepositoryNotFoundError, RevisionNotFoundError) as e:
        raise FileNotFoundError(f"no {file} in a folder or in a repository of the Hugging Face Hub called {repo_id!r}") from e


# --------------------------------------------------------------------------------------------------
# The Hub
# --------------------------------------------------------------------------------------------------
def push(circuit: Circuit, repo_id: str, title: str = "", private: bool = False, token: Optional[str] = None) -> str:
    from huggingface_hub import HfApi

    if not circuit.measured:
        raise ValueError("this circuit has no numbers yet: circuit = m.measure(circuit, pair)")
    api = HfApi(token=token)
    repo_id = api.create_repo(repo_id, private=private, exist_ok=True).repo_id
    with tempfile.TemporaryDirectory() as folder:
        save(circuit, folder, title, repo_id)
        api.upload_folder(repo_id=repo_id, folder_path=folder, commit_message="A circuit found with conewise")
    return f"https://huggingface.co/{repo_id}"


def _cell(text: str) -> str:
    """Text of a prompt for a table cell: nothing in it may act as Markdown or HTML."""
    text = html.escape(text)
    for character in "\\`*_{}[]()#+!|~":
        text = text.replace(character, f"&#{ord(character)};")
    return text.replace("\n", "<br>")


def page(circuit: Circuit, title: str = "", repo_id: str = "") -> str:
    """The README of a shared circuit."""
    share, model = len(circuit) / circuit.layout.n_edges, circuit.model
    of = f"[{model}](https://huggingface.co/{model})" if model else "the model"
    lines = ["---", "library_name: conewise", "tags:", "- conewise", "- circuit", "- mechanistic-interpretability", "---", ""]
    lines += [f"# {' '.join(title.split()) or 'A circuit in ' + (model or 'a language model')}", ""]
    text = f"{len(circuit):,} of the {circuit.layout.n_edges:,} connections in {of} ({share:.1%})."
    if circuit.measured:
        kind = " that the search did not see" if circuit.held_out else ""
        text += f" On {plural(circuit.prompts, 'prompt')}{kind}, they keep {circuit.faithfulness:.0%} of the model's preference"
        text += " for the right answer."
        text += " Every other connection carries what it carries on a second prompt, which has another answer."
    lines += [text, ""]
    if circuit.examples:
        lines += ["## The question", "", "| Prompt | Answer | Second prompt | Its answer |", "| --- | --- | --- | --- |"]
        lines += [f"| {_cell(a)} | {_cell(yes)} | {_cell(b)} | {_cell(no)} |" for a, b, yes, no in circuit.examples] + [""]
    if circuit.measured:
        lines += ["## The strongest connections", "", "| From | To | Effect |", "| --- | --- | ---: |"]
        lines += [f"| `{e['source']}` | `{e['target']}` | {e['effect']:+.3f} |" for e in circuit.edges(12)]
        lines += [
            "",
            "The effect is an estimate of how much the difference between the two answers shrinks without that connection.",
        ]
        lines += ["`a9.h9` is head 9 of layer 9, which reads through `<q>`, `<k>` and `<v>`. `m0` is the MLP of layer 0.", ""]
    lines += ["## Open it", "", "```bash", "pip install conewise", "```", "", "```python", "import conewise as cw", ""]
    lines += [f'm = cw.load("{model or "the/model"}")', f'circuit = cw.Circuit.load("{repo_id or "this/repository"}")']
    lines += ["print(circuit)", "", "# the same connections on prompts of your own"]
    lines += ["print(m.measure(circuit, m.pair(clean=..., corrupt=..., answer=..., foil=...)))", "```", ""]
    lines += [f"Found with [conewise]({HOME}). [More circuits](https://huggingface.co/models?other=conewise)", ""]
    return "\n".join(lines)
