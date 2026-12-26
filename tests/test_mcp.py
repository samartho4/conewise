"""The MCP server, driven by the official SDK like an agent would, and by raw lines for what clients get wrong."""

import asyncio
import json
import os
import re
import subprocess
import sys

import pytest
import torch

import conewise as cw
from conewise.capsule import show
from conewise.mcp import TOOLS, VERSIONS, Session, check, handle

from .test_capsule import save_tiny
from .test_sandbox import can_confine

CLEAN = "when john and mary went to the store john gave a drink to"
CORRUPT = "when john and mary went to the store mary gave a drink to"
QUESTION = {"clean": CLEAN, "corrupt": CORRUPT, "answer": " mary", "foil": " john"}
ENV = {"PYTHONPATH": os.pathsep.join(p for p in sys.path if p), "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1"}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return str(save_tiny(tmp_path_factory.mktemp("model") / "tiny"))


@pytest.fixture(scope="module")
def session(folder, tmp_path_factory):
    session = Session(tmp_path_factory.mktemp("workspace"))
    call(session, "load_model", name=folder)
    call(session, "make_pair", **QUESTION)
    yield session
    session.close()


def ask(session, method, params=None, **more):
    message = {"jsonrpc": "2.0", "id": 7, "method": method} | ({} if params is None else {"params": params}) | more
    reply = handle(session, json.dumps(message).encode())
    assert reply.endswith(b"\n") and reply.count(b"\n") == 1
    return json.loads(reply, parse_constant=lambda c: pytest.fail(f"{c} is not JSON"))


def call(session, tool, /, fails=False, **arguments):
    result = ask(session, "tools/call", {"name": tool, "arguments": arguments})["result"]
    assert result["isError"] is fails, result
    return result["content"][0]["text"], result.get("structuredContent")


# ---- the whole way, with the official client -------------------------------------------------------
def server(mcp, workspace):
    command = ["-m", "conewise.cli", "serve", "--workspace", str(workspace)]
    return mcp.StdioServerParameters(command=sys.executable, args=command, env=ENV)


@can_confine
def test_an_agent_works_through_the_official_client(folder, tmp_path):
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    async def work():
        async with stdio_client(server(mcp, tmp_path)) as (read, write), mcp.ClientSession(read, write) as client:

            async def use(tool, fails=False, **arguments):
                result = (await client.call_tool(tool, arguments)).model_dump(by_alias=True)
                assert result["isError"] is fails, result
                return result["content"][0]["text"], result["structuredContent"]

            hello = (await client.initialize()).model_dump(by_alias=True)
            assert hello["protocolVersion"] == VERSIONS[-1] and hello["serverInfo"]["name"] == "conewise"
            await client.send_ping()
            assert [t.name for t in (await client.list_tools()).tools] == [t["name"] for t in TOOLS]

            text, _ = await use("patch", fails=True, pair_id="pair_1", site="z")
            assert "call load_model first" in text
            text, about = await use("load_model", name=folder)
            assert "3 layers, 4 heads" in text and about["d_model"] == 32
            text, pair = await use("make_pair", **QUESTION)
            assert pair["differs"] == [8] and re.search(r"8 +'john' +'mary' +<- differs", text)
            text, patch = await use("patch", pair_id=pair["pair_id"], site="z", top_k=3)
            assert len(patch["top"]) == 3 and "less work" in text and patch["file"] in text
            assert len(json.load(open(patch["file"]))["effect"]) == 3
            await use("ablate", pair_id=pair["pair_id"], site="mlp_out", value="mean", layers=[0, 2])
            await use("steer", pair_id=pair["pair_id"], layer=1, coefficients=[-1, 1])
            _, run = await use("run_python", code="result = [m.n_layers, len(pair_1), len(results), torch.rand(1)]")
            assert run["result"][:3] == [3, 1, 4]
            text, _ = await use("run_python", fails=True, code="import socket\nsocket.create_connection(('127.0.0.1', 9))")
            assert "Error" in text
            _, about = await use("status")
            assert about["results"] == ["pair_1", "patch_2", "ablate_3", "steer_4", "run_5"]
            # The capsule repeats all of it in a new process and gets the same numbers.
            text, saved = await use("save_capsule", path="first", title="What an agent did", check=True)
            assert saved["verified"] is True and re.search(r"all \d\d values agree", text)

    asyncio.run(work())


def test_clients_of_newer_protocols_fall_back(tmp_path):
    """They first try a method that we do not know, and expect a proper error."""
    mcp = pytest.importorskip("mcp")
    if not hasattr(mcp, "Client"):
        pytest.skip("needs version 2 of the SDK")

    async def connect():
        async with mcp.Client(server(mcp, tmp_path)) as client:
            return client.protocol_version, len((await client.list_tools()).tools)

    assert asyncio.run(connect()) == (VERSIONS[-1], len(TOOLS))


NOISY = """
import os, subprocess, sys
from conewise import mcp

def noisy(name, **options):
    print("noise from print")
    os.write(1, b"noise from os.write")
    subprocess.run("echo noise from echo; cat", shell=True)  # cat would eat our messages if it could
    return load(name, **options)

load, mcp.load = mcp.load, noisy
mcp.serve(mcp.Session(sys.argv[1]))
"""


def test_nothing_but_messages_reaches_stdout(folder, tmp_path):
    messages = [
        {"jsonrpc": "2.0", "id": "a", "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "load_model", "arguments": {"name": folder}}},
        {"jsonrpc": "2.0", "id": 3, "method": "ping"},
    ]
    p = subprocess.run([sys.executable, "-c", NOISY, tmp_path], env=os.environ | ENV, capture_output=True, text=True,
                       input="".join(json.dumps(m) + "\n" for m in messages))  # fmt: skip
    assert p.returncode == 0, p.stderr
    replies = [json.loads(line) for line in p.stdout.splitlines()]
    assert [r["id"] for r in replies] == ["a", 2, 3] and replies[0]["result"]["protocolVersion"] == "2025-03-26"
    assert replies[1]["result"]["isError"] is False
    assert all(f"noise from {x}" in p.stderr for x in ("print", "os.write", "echo"))


# ---- protocol --------------------------------------------------------------------------------------
@pytest.mark.parametrize("asked", [*VERSIONS, "2025-11-25", "1.0"])
def test_version_negotiation(session, asked):
    result = ask(session, "initialize", {"protocolVersion": asked, "capabilities": {}, "clientInfo": {}})["result"]
    assert result["protocolVersion"] == (asked if asked in VERSIONS else VERSIONS[-1])
    assert result["capabilities"] == {"tools": {"listChanged": False}}


@pytest.mark.parametrize(
    "line,code",
    [
        (b"{not json", -32700),
        (b"\xff\xfe", -32700),
        (b"[" * 100_000, -32700),
        (b"[]", -32600),
        (b"3", -32600),
        (b'{"id": 1, "method": "ping"}', -32600),
        (b'{"jsonrpc": "2.0", "id": null, "method": "ping"}', -32600),
        (b'{"jsonrpc": "2.0", "id": 1}', -32600),
        (b'{"jsonrpc": "2.0", "id": 1, "method": "server/discover"}', -32601),
        (b'{"jsonrpc": "2.0", "id": 1, "method": "resources/list"}', -32601),
        (b'{"jsonrpc": "2.0", "id": 1, "method": "initialize"}', -32602),
        (b'{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": [1]}', -32602),
        (b'{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}}', -32602),
        (b'{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "close"}}', -32602),
        (b'{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "status", "arguments": 3}}', -32602),
    ],
)
def test_protocol_errors(session, line, code):
    reply = json.loads(handle(session, line))
    assert reply["error"]["code"] == code and reply["error"]["message"] and "result" not in reply
    assert reply["id"] == (1 if code in (-32601, -32602) else None)


def test_what_gets_no_reply(session):
    for line in (
        b"\n",
        b'{"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}',
        b'{"jsonrpc": "2.0", "method": "unknown/notification"}',
        b'{"jsonrpc": "2.0", "id": 5, "result": {}}',
        b'[{"jsonrpc": "2.0", "method": "notifications/initialized"}]',
    ):
        assert handle(session, line) is None


def test_batches(session):
    batch = [{"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"jsonrpc": "2.0", "method": "notifications/x"}, 5]
    replies = json.loads(handle(session, json.dumps(batch).encode()))
    assert (
        replies[0] == {"jsonrpc": "2.0", "id": 1, "result": {}} and replies[1]["error"]["code"] == -32600 and len(replies) == 2
    )


@pytest.mark.parametrize(
    "tool,arguments,message",
    [
        ("load_model", {}, "must have 'name'"),
        ("load_model", {"name": 3}, "name must be of type string"),
        ("load_model", {"name": "x", "dtype": "int3"}, "dtype must be one of auto"),
        ("load_model", {"name": "x", "verbose": True}, "no 'verbose'; it has name, dtype"),
        ("patch", {"pair_id": "pair_1", "site": "resid"}, "site must be one of resid_pre"),
        ("patch", {"pair_id": "pair_1", "site": "z", "layers": []}, "layers must be longer"),
        ("patch", {"pair_id": "pair_1", "site": "z", "layers": [0, -1]}, r"layers\[1\] must be at least 0"),
        ("patch", {"pair_id": "pair_1", "site": "z", "layers": [True]}, r"layers\[0\] must be of type integer"),
        ("patch", {"pair_id": "pair_1", "site": "z", "positions": "last"}, "positions must be one of each, all, or"),
        ("patch", {"pair_id": "pair_1", "site": "z", "top_k": 1000}, "top_k must be at most 100"),
        ("run_python", {"code": "1", "timeout": 0}, "timeout must be more than 0"),
        ("steer", {"pair_id": "pair_1", "layer": 1, "coefficients": [1e400]}, r"coefficients\[0\] must be finite"),
    ],
)
def test_bad_arguments_are_explained(session, tool, arguments, message):
    line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})
    error = json.loads(handle(session, line.replace("Infinity", "1e400").encode()))["error"]
    assert error["code"] == -32602 and tool in error["message"]
    with pytest.raises(ValueError, match=message):
        check(next(t["inputSchema"] for t in TOOLS if t["name"] == tool), arguments)


def test_tool_descriptions_are_complete():
    for tool in TOOLS:
        schema = tool["inputSchema"]
        assert tool["description"] and set(schema["required"]) <= set(schema["properties"]) and schema["type"] == "object"
        assert schema["additionalProperties"] is False and hasattr(Session, tool["name"])
    assert len(json.dumps(TOOLS)) < 12_000  # an agent pays for these with every message


# ---- tools -----------------------------------------------------------------------------------------
def test_numbers_are_those_of_the_library(session, folder):
    m = cw.load(folder)
    pair = m.pair(CLEAN, CORRUPT, " mary", " john")
    for tool, arguments, want in [
        ("patch", {"site": "z", "layers": [0, 2]}, m.patch(pair, "z", layers=[0, 2])),
        ("patch", {"site": "resid_pre", "direction": "noise"}, m.patch(pair, "resid_pre", direction="noise")),
        ("patch", {"site": "q", "heads": [2], "positions": [8, 12]}, m.patch(pair, "q", units=[2], positions=[8, 12])),
        ("ablate", {"site": "z", "value": "mean"}, m.ablate(pair, "z", "mean")),
        ("ablate", {"site": "resid_pre"}, m.ablate(pair, "resid_pre")),
        ("ablate", {"site": "mlp_out", "value": 0.5, "positions": "each"}, m.ablate(pair, "mlp_out", 0.5, positions="each")),
    ]:  # fmt: skip
        _, about = call(session, tool, pair_id="pair_1", **arguments)
        saved = json.load(open(about["file"]))
        assert saved["axes"] == {name: list(labels) for name, labels in want.axes}
        torch.testing.assert_close(torch.tensor(saved["effect"]), want.effect(), atol=1e-4, rtol=1e-3)
        assert about["top"][0].keys() == want.top(1)[0].keys() and about["base"] == pytest.approx(
            float(want.base.mean()), abs=1e-5
        )


def test_steering_moves_clean_towards_corrupt(session):
    """At the last layer's input, taking the whole difference away gives the corrupt run."""
    _, pair = call(session, "make_pair", **QUESTION)
    _, about = call(session, "steer", pair_id=pair["pair_id"], layer=2, coefficients=[-1, 0, 1])
    rows = {row["coefficient"]: row["effect"] for row in about["top"]}
    assert rows[0] == 0 and rows[-1] != 0 and about["base"] == pytest.approx(pair["clean"], abs=1e-5)


def test_answers_are_short_and_the_file_has_everything(session):
    long = " ".join(["when john and mary went"] * 12)
    _, pair = call(session, "make_pair", clean=long, corrupt="ann" + long[4:], answer="store", foil="book")
    text, about = call(session, "patch", pair_id=pair["pair_id"], site="z", positions="each", top_k=100)
    assert about["interventions"] == 3 * 4 * 60 and len(about["top"]) == 100 and len(text) < 8000
    assert torch.tensor(json.load(open(about["file"]))["effect"]).shape == (3, 4, 60)


def test_pairs_that_cannot_work_are_explained(session):
    text, _ = call(session, "make_pair", True, **QUESTION | {"corrupt": CLEAN.replace("store john", "store john and ann")})
    assert "clean has 13 tokens and corrupt has 15" in text and "From position 9 on, clean has nothing where" in text
    assert "corrupt has ['and', 'ann']" in text
    assert "same tokens" in call(session, "make_pair", True, **QUESTION | {"corrupt": CLEAN})[0]
    assert "begin with the same token" in call(session, "make_pair", True, **QUESTION | {"foil": "mary went"})[0]
    assert "2 prompts and corrupt has 1" in call(session, "make_pair", True, **QUESTION | {"clean": [CLEAN, CLEAN]})[0]
    assert "3 entries for 1 prompts" in call(session, "make_pair", True, **QUESTION | {"answer": ["a", "b", "c"]})[0]
    text, about = call(session, "make_pair", **QUESTION | {"answer": " mary went"})
    assert "more than one token" in text and about["notes"]


def test_several_prompts(session):
    clean, corrupt = [CLEAN, "when john gave a book to"], [CORRUPT, "when ann gave a book to"]
    text, about = call(session, "make_pair", clean=clean, corrupt=corrupt, answer=[" mary", " ann"], foil=" john")
    assert about["prompts"] == 2 and about["differs"] == [1, 8] and "2 prompt(s)" in text
    text, about = call(session, "patch", pair_id=about["pair_id"], site="resid_pre")
    assert "token in the first prompt" in text and len(json.load(open(about["file"]))["base"]) == 2


@pytest.mark.parametrize(
    "arguments,message",
    [
        ({"pair_id": "pair_99", "site": "z"}, "no pair 'pair_99' (pairs: pair_1"),
        ({"pair_id": "pair_1", "site": "mlp_out", "heads": [0]}, "mlp_out has no heads"),
        ({"pair_id": "pair_1", "site": "z", "heads": [4]}, "heads go from 0 to 3"),
        ({"pair_id": "pair_1", "site": "z", "layers": [3]}, "layers go from 0 to 2"),
        ({"pair_id": "pair_1", "site": "z", "positions": [13]}, "positions go from 0 to 12"),
    ],
)
def test_places_that_do_not_exist(session, arguments, message):
    assert message in call(session, "patch", True, **arguments)[0]


def test_huge_sweeps_are_refused(session, monkeypatch):
    monkeypatch.setattr("conewise.mcp.MAX_INTERVENTIONS", 100)
    text, _ = call(session, "patch", True, pair_id="pair_1", site="z", positions="each")
    assert "that is 156 interventions, more than 100" in text


def test_failures_inside_a_tool_are_answers(session, tmp_path):
    text, _ = call(session, "load_model", True, name=str(tmp_path / "nothing"))
    assert "nothing" in text and session.m is not None  # the loaded model is still there
    assert ask(session, "ping")["result"] == {}


@can_confine
def test_run_python_reports_everything(session):
    text, about = call(
        session, "run_python", code="print('hello')\nopen('plot.txt', 'w').write('x')\nresult = {'n': float('nan')}"
    )
    assert "hello" in text and about["result"] == {"n": "NaN"} and about["files"][0].endswith("plot.txt")
    text, about = call(session, "run_python", True, code="x = 1\nraise KeyError(x)")
    assert "KeyError: 1" in text and "line 2" in text and about["exit"] == "error"
    text, about = call(session, "run_python", True, code="while True: pass", timeout=0.5)
    assert about["exit"] == "timeout" and "limit of 0.5 s" in text
    text, about = call(session, "run_python", code="print('x' * 100_000)\nresult = list(range(10_000))")
    assert len(text) < 20_000 and about["result"] is None and "bytes omitted" in text


@can_confine
def test_what_a_capsule_is_made_of(folder, tmp_path):
    session = Session(tmp_path)
    try:
        assert "nothing to save" in call(session, "save_capsule", True, path="x", title="t")[0]
        call(session, "load_model", name=folder)
        call(session, "make_pair", **QUESTION)
        call(session, "run_python", code="result = results['pair_1']['clean'][0]")
        call(session, "run_python", True, code="fails")  # failures are not part of the experiment
        text, about = call(session, "save_capsule", path="sub/x", title='Odd "title" \\ here')
        assert about["path"] == str(tmp_path / "sub" / "x.cone") and "not from the Hugging Face Hub" in text
        assert "exists already" in call(session, "save_capsule", True, path="sub/x.cone", title="again")[0]
    finally:
        session.close()
    capsule = show(about["path"])
    assert capsule["title"] == 'Odd "title" \\ here' and capsule["models"] == [{"id": folder, "revision": None}]
    assert "inputs/run_2.py" in capsule["files"] and "inputs/run_3.py" not in capsule["files"]
    assert capsule["source"].splitlines()[-5:] == [
        f"    m = cw.load({folder!r}, dtype='auto')",
        f"    pair_1 = m.pair({CLEAN!r}, {CORRUPT!r}, ' mary', ' john')",
        "    out['pair_1'] = metric(m, pair_1)",
        "    out['run_2'] = snippet('run_2', cw=cw, torch=torch, m=m, pair_1=pair_1, results=dict(out))",
        "    return out",
    ]
    assert list(capsule["results"]) == ["pair_1", "run_2"]
