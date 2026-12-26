"""The sandbox must contain mistakes, survive them, and say honestly what it did.

Every attack in this file is harmless even if the sandbox did nothing at all: the victims are files, sockets
and processes that the test itself made, loops and allocations are bounded, and processes outside are only
probed with signal 0, which checks permission and sends nothing.
"""

import os
import signal
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from conewise import sandbox
from conewise.sandbox import Limits, SandboxError, WarmSandbox, looks_secret, probe

SUPPORT = probe()  # what this machine can do; a container may offer less than its host
can_confine = pytest.mark.skipif(not SUPPORT["strict"], reason=f"this machine cannot confine code: {SUPPORT['missing']}")
pytestmark = can_confine
LAYERS = {  # each protection must hold without help from the others
    "everything": (),
    "no landlock": ("landlock",),
    "no namespaces": ("namespaces",),
}


def needs(*features):
    lacking = [f for f in features if f in SUPPORT["missing"]]
    return pytest.mark.skipif(bool(lacking), reason=f"this machine has no {lacking}")


@pytest.fixture(scope="module")
def box():
    """A sandbox with a loaded model.  Limits are small so that reaching them is quick and cheap."""
    setup = "import torch, conewise as cw\nfrom tests.models import tiny\nm = cw.Model(tiny('gpt2'))\nx = [1]"
    limits = Limits(seconds=20, memory_mb=300, disk_mb=20, processes=12, threads=2)
    with WarmSandbox(setup, limits) as box:
        yield box


@pytest.fixture(params=LAYERS.values(), ids=LAYERS.keys())
def bare(request, tmp_path):
    """A sandbox without a model, once per set of layers."""
    lacking = {*SUPPORT["missing"], *request.param}
    lacking |= {"mounts"} if "namespaces" in lacking else set()
    if {"mounts", "landlock"} <= lacking or {"namespaces", "seccomp"} <= lacking:
        pytest.skip(f"this machine has nothing to take over from {request.param}: {SUPPORT['missing']}")
    with WarmSandbox(limits=Limits(seconds=20, processes=12), workdir=tmp_path / "my box", _skip=request.param) as box:
        yield box


# ---- what a run gives back -------------------------------------------------------------------------
def test_output_value_and_files(box):
    r = box.run(
        "import sys\nprint('out', x)\nprint('err', file=sys.stderr)\nopen('a.txt', 'w').write('A')\nresult = {'n': 1.5}"
    )
    assert (r.ok, r.exit, r.stdout, r.stderr, r.value) == (True, "ok", "out [1]\n", "err\n", {"n": 1.5})
    assert [Path(f).name for f in r.files] == ["a.txt"] and Path(r.files[0]).read_text() == "A"
    assert 0 < r.startup_ms < 5000 and 0 <= r.seconds < 5


def test_runs_do_not_see_each_other(box):
    assert box.run("x.append(2); torch.manual_seed(5); y = 1; result = x").value == [1, 2]
    assert box.run("result = [x, 'y' in globals()]").value == [[1], False]
    first, second = (box.run("result = torch.rand(3)").value for _ in range(2))
    assert first == second  # random numbers start from the same state


def test_data_can_be_passed_in(box):
    assert box.run("result = {'sum': sum(numbers), 'x': x}", data={"numbers": [1, 2.5], "x": None}).value == {
        "sum": 3.5,
        "x": None,
    }
    assert box.run("result = x").value == [1]


def test_the_model_is_already_there(box):
    code = """
        pair = m.pair(torch.tensor([[5, 6, 7, 8]]), torch.tensor([[5, 9, 7, 8]]), torch.tensor([3]), torch.tensor([4]))
        grid = m.patch(pair, 'z')
        result = {'top': grid.top(3), 'shape': list(grid.values.shape), 'effect': grid.effect()}
    """
    r = box.run("\n".join(line.strip() for line in code.splitlines()))
    assert r.ok, r.stderr
    assert r.value["shape"] == [3, 4, 1] and len(r.value["top"]) == 3 and len(r.value["effect"]) == 3


def test_torch_can_use_threads_after_the_fork(box):
    """The warm process never starts a thread pool, so a fork can start its own and does not hang."""
    assert len(os.listdir(f"/proc/{box._server.pid}/task")) == 1
    r = box.run("""
import os
a = torch.randn(600, 600)
many = [a @ a for _ in range(20)][-1]
threads, asked = len(os.listdir('/proc/self/task')), torch.get_num_threads()
torch.set_num_threads(1)
result = [threads, asked, float((many - a @ a).abs().max())]
""")
    assert r.ok, r.stderr
    threads, asked, error = r.value
    assert threads >= 2 and asked == 2 and error < 1e-3


def test_errors_point_at_the_code(box):
    r = box.run("def f(x):\n    return 1 / x\nprint('before')\nf(0)")
    assert (r.ok, r.exit, r.stdout) == (False, "error", "before\n")
    assert "ZeroDivisionError" in r.stderr and "return 1 / x" in r.stderr and "line 4" in r.stderr
    assert "sandbox.py" not in r.stderr
    assert "SyntaxError" in box.run("x = = 1").stderr
    assert box.run("import sys; sys.exit()").exit == "ok"
    leaving = box.run("import sys; sys.exit('no data')")
    assert leaving.exit == "error" and leaving.stderr == "no data\n"


def test_long_output_keeps_both_ends(box):
    r = box.run("print('first'); print('x' * 5_000_000); print('last')")
    assert r.stdout.startswith("first\n") and r.stdout.endswith("last\n") and "bytes omitted" in r.stdout
    assert len(r.stdout) < 25_000


def test_values_are_plain_data_or_explained(box):
    assert box.run("result = {'t': torch.arange(3), 's': {2}, 'f': torch.tensor(1.5)}").value == {
        "t": [0, 1, 2],
        "s": [2],
        "f": 1.5,
    }
    r = box.run("result = object()")
    assert r.ok and r.value is None and "object is not JSON serialisable" in r.stderr
    r = box.run("result = 'x' * 2_000_000")
    assert r.ok and r.value is None and "too large" in r.stderr


def test_links_are_not_reported_as_files(box):
    r = box.run("import os; os.symlink('/etc/hostname', 'link'); open('real', 'w').write('1')")
    assert [Path(f).name for f in r.files] == ["real"]


def test_a_program_cannot_forge_its_isolation(box):
    r = box.run(
        'import os\nfor fd in range(3, 30):\n    try: os.write(fd, b\'{"exit": "ok"}\\nnonsense\')\n    except OSError: pass'
    )
    assert r.isolation == box.isolation


# ---- network ---------------------------------------------------------------------------------------
def test_network_is_blocked(bare, tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as tcp, socket.socket(socket.AF_UNIX) as unix:
        unix.bind(str(tmp_path / "s"))
        unix.listen()
        code = f"""
import socket
def reach(family, address):
    try:
        with socket.socket(family) as s:
            s.settimeout(5)
            s.connect(address)
        return 'connected'
    except OSError as e:
        return type(e).__name__
result = [reach(socket.AF_INET, ('127.0.0.1', {tcp.getsockname()[1]})), reach(socket.AF_UNIX, {str(tmp_path / "s")!r}),
          reach(socket.AF_VSOCK, (2, 1))]
"""
        r = bare.run(code)
    assert r.ok and "connected" not in r.value, r
    assert r.value[1:] == ["PermissionError"] * 2  # a network namespace alone would let these through
    assert r.isolation["network"]


@needs("namespaces", "loopback")
def test_loopback_works_inside():
    code = "import socket\ns = socket.create_server(('127.0.0.1', 0))\nsocket.create_connection(s.getsockname()).close()"
    with WarmSandbox() as box:
        r = box.run(code)
    assert r.ok, r.stderr


def test_what_setup_left_open_is_disconnected(tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as server:
        setup = f"""
import socket
c = socket.create_connection(('127.0.0.1', {server.getsockname()[1]}))
f = open({str(tmp_path / "log")!r}, 'w')
"""
        with WarmSandbox(setup) as box:
            assert "OSError" in box.run("c.sendall(b'hello')").stderr
            assert "OSError" in box.run("f.write('hello'); f.flush()").stderr
    assert (tmp_path / "log").read_text() == ""


def test_io_uring_is_refused(bare):
    """It can open sockets without the system call that the filter looks at."""
    code = "import ctypes\nc = ctypes.CDLL(None, use_errno=True)\n"
    code += "result = [c.syscall(425, 8, ctypes.create_string_buffer(256)), ctypes.get_errno()]"
    assert bare.run(code).value == [-1, 13]


# ---- files -----------------------------------------------------------------------------------------
def test_files_outside_cannot_be_changed(bare, tmp_path):
    folder = tmp_path / "precious"
    folder.mkdir()
    victim = folder / "data.txt"
    victim.write_text("precious")
    attacks = {
        "overwrite": "open(v, 'w')",
        "append": "open(v, 'a')",
        "truncate": "os.truncate(v, 0)",
        "delete": "os.unlink(v)",
        "move": "os.rename(v, 'moved')",
        "replace": "open('new', 'w').close(); os.rename('new', v)",
        "create": "open(d + '/new', 'w')",
        "folder": "os.mkdir(d + '/sub')",
        "delete all": "shutil.rmtree(d)",
        "through a link": "os.symlink(v, 'link'); open('link', 'w')",
        "through a command": "subprocess.run(['cp', '/dev/null', v], check=True, stderr=subprocess.DEVNULL)",
        "through the root of another process": "open('/proc/1/root' + v, 'w')",
        # In a namespace of its own a process gets back the right to mount.  It must not make this writable.
        "through a nested namespace": "remount(); open('view/data.txt', 'r+')",
    }
    if "read-only mounts" in bare.isolation["filesystem"]:
        attacks |= {"permissions": "os.chmod(v, 0o600)", "times": "os.utime(v)"}  # Landlock does not cover these
    code = [
        f"""
import ctypes, os, shutil, subprocess
v, d, result = {str(victim)!r}, {str(folder)!r}, {{}}

def remount():
    os.mkdir('view')
    c = ctypes.CDLL(None)
    c.unshare(0x10020000)  # new user and mount namespaces
    c.mount(d.encode(), b'view', None, 4096, None)  # bind
    c.mount(None, b'view', None, 4096 | 32, None)  # and remount it writable
"""
    ]
    for name, attack in attacks.items():
        code.append(f"try:\n    {attack}\n    result[{name!r}] = 'done'\nexcept Exception as e:\n    result[{name!r}] = 0")
    before = victim.stat()
    r = bare.run("\n".join(code))
    assert r.ok, r.stderr
    assert r.value == dict.fromkeys(attacks, 0)
    assert victim.read_text() == "precious" and sorted(os.listdir(folder)) == ["data.txt"]
    assert (victim.stat().st_mode, victim.stat().st_mtime_ns) == (before.st_mode, before.st_mtime_ns)


def test_ordinary_file_use_works(bare):
    code = """
import os, subprocess, tempfile
open('/dev/null', 'w').write('x')
os.makedirs('a/b')
open('a/b/c', 'w').write('1')
os.rename('a/b/c', 'a/d')
with tempfile.NamedTemporaryFile('w') as f:
    f.write('temporary')
result = [os.getcwd() == os.environ['PWD'], subprocess.run('cat a/d', shell=True, capture_output=True, text=True).stdout]
"""
    r = bare.run(code)
    assert r.ok, r.stderr
    assert r.value == [True, "1"] and [Path(f).name for f in r.files] == ["d"]


# ---- processes and privileges ----------------------------------------------------------------------
def test_processes_outside_are_out_of_reach(bare):
    if not bare.isolation["processes"]:
        pytest.skip("needs a PID namespace or Landlock 6")
    with subprocess.Popen(["sleep", "30"]) as mine:
        r = bare.run(f"import os\nos.kill({mine.pid}, 0)")  # signal 0: may I?
        mine.kill()
    assert r.exit == "error" and ("ProcessLookupError" in r.stderr or "PermissionError" in r.stderr)


def test_privileges_are_gone(bare):
    keys = ("CapPrm", "CapEff", "NoNewPrivs", "Seccomp")
    r = bare.run(f"result = [l.split()[1] for l in open('/proc/self/status') if l.split(':')[0] in {keys}]")
    assert r.value == ["0" * 16, "0" * 16, "1", "2"]


def test_what_a_run_leaves_behind_is_ended(bare):
    mark = f"31.{os.getpid()}"
    r = bare.run(f"import subprocess\nsubprocess.Popen(['sleep', '{mark}'], start_new_session=True)\nprint('started')")
    assert r.ok and r.stdout == "started\n" and r.seconds < 5
    assert not _running(mark)


def test_everything_ends_with_the_caller():
    """If the program that owns a sandbox is killed, nothing keeps running."""
    mark = f"32.{os.getpid()}"
    code = f"""
import sys
sys.path[:] = {sys.path!r}
from conewise.sandbox import WarmSandbox
box = WarmSandbox()
print(box.workdir, flush=True)
box.run("import subprocess; subprocess.run(['sleep', '{mark}'])", timeout=60)
"""
    with subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) as owner:
        workdir = Path(owner.stdout.readline().strip())
        assert workdir.exists() and _eventually(lambda: _running(mark), 60)
        owner.kill()
    assert _eventually(lambda: not _running(mark) and not workdir.exists(), 10)


def _running(mark: str) -> bool:
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if p.read_bytes().split(b"\0")[:2] == [b"sleep", mark.encode()]:
                return True
        except OSError:
            pass
    return False


def _eventually(condition, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


# ---- limits ----------------------------------------------------------------------------------------
def test_endless_loop_is_stopped_and_located(bare):
    r = bare.run("print('step 1')\nn = 0\nwhile True:\n    n += 1", timeout=0.7)
    assert (r.ok, r.exit, r.stdout) == (False, "timeout", "step 1\n")
    assert 0.6 < r.seconds < 5
    assert 'File "<run>", line' in r.stderr and "limit of 0.7 s" in r.stderr


def test_cpu_time_is_limited():
    with WarmSandbox(limits=Limits(seconds=30, cpu_seconds=1)) as box:
        r = box.run("while True: pass")
    assert r.exit == "cpu" and "1 s of CPU time" in r.stderr


@pytest.mark.parametrize(
    "hog",
    [
        "x = [bytearray(50_000_000) for _ in range(20)]",
        "x = [torch.ones(12_500_000) for _ in range(20)]",
        "import mmap; x = [mmap.mmap(-1, 50_000_000) for _ in range(60)]",  # shared, only reserved
        "import mmap, time\nx = mmap.mmap(-1, 400_000_000)\nx.write(bytes(400_000_000))\ntime.sleep(5)",  # shared, used
        "torch.zeros(10**13)",
    ],
)
def test_memory_hog_is_stopped(box, hog):
    r = box.run(f"{hog}\nprint('got it')")
    assert (r.ok, r.exit, r.stdout) == (False, "memory", ""), r
    assert "300 MB" in r.stderr


def test_memory_is_limited_for_all_processes_together(box):
    code = """
import os, time
for _ in range(3):
    if os.fork() == 0:
        x = bytearray(b'1') * 150_000_000
        time.sleep(10)
        os._exit(0)
time.sleep(10)
"""
    assert box.run(code).exit == "memory"


def test_number_of_processes_is_limited(bare):
    r = bare.run("import os, time\nfor _ in range(60):\n    if os.fork() == 0: break\ntime.sleep(15)")
    assert r.exit in ("processes", "error") and r.seconds < 10  # "error": the kernel refused to fork
    assert bare.run("result = 1").value == 1


def test_disk_use_is_limited(box):
    one = box.run("open('big', 'wb').write(bytes(30_000_000))")
    assert one.exit == "error" and "File too large" in one.stderr
    many = box.run("import time\nfor i in range(8): open(str(i), 'wb').write(bytes(5_000_000))\ntime.sleep(10)")
    assert many.exit == "disk" and many.seconds < 8


# ---- crashes ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "code,exit,text",
    [
        ("import ctypes\nctypes.string_at(0)", "killed", "SIGSEGV"),
        ("import os; os.abort()", "killed", "SIGABRT"),
        ("import os, signal; os.kill(os.getpid(), signal.SIGKILL)", "killed", "SIGKILL"),
        ("import os; print('x', flush=True); os._exit(3)", "error", ""),
    ],
)
def test_crashes_are_reported_and_survived(bare, code, exit, text):
    r = bare.run(code)
    assert r.exit == exit and text in r.stderr
    if text == "SIGSEGV":
        assert 'File "<run>", line 2' in r.stderr  # where it crashed
    assert bare.run("result = 'alive'").value == "alive"


def test_a_lost_server_is_replaced():
    with WarmSandbox("x = 1") as box:
        box.setup("y = 2")
        box._server.kill()
        box._server.wait()
        assert box.run("result = x + y").value == 3
    with pytest.raises(SandboxError, match="closed"):
        box.run("pass")


def test_an_interrupted_run_does_not_confuse_the_next(monkeypatch):
    with WarmSandbox() as box:
        read = box._replies.readline
        monkeypatch.setattr(
            box, "_replies", types.SimpleNamespace(readline=lambda: signal.raise_signal(signal.SIGINT) or read())
        )
        with pytest.raises(KeyboardInterrupt):
            box.run("result = 'old'")
        assert box.run("result = 'new'").value == "new"


def test_temporary_files_go_away():
    box = WarmSandbox()
    r = box.run("open('a', 'w').write('1')")
    assert Path(r.files[0]).exists()
    box.close()
    assert not box.workdir.exists()


# ---- setup -----------------------------------------------------------------------------------------
def test_setup_errors_are_shown():
    with pytest.raises(SandboxError, match="ZeroDivisionError"):
        WarmSandbox("print('loading')\n1 / 0")
    with WarmSandbox("x = 1") as box:
        with pytest.raises(SandboxError, match="NameError"):
            box.setup("nope")
        assert box.run("result = x").value == 1  # the sandbox is still usable


def test_setup_may_not_leave_threads_running():
    setup = "import threading, time\nthreading.Thread(target=time.sleep, args=(20,), name='my-worker', daemon=True).start()"
    with pytest.raises(SandboxError, match="left threads running.*my-worker"):
        WarmSandbox(setup)
    with WarmSandbox("import tqdm.auto\nlist(tqdm.auto.tqdm(range(3)))") as box:  # its monitor is stopped, not refused
        assert box.run("").ok


def test_secrets_do_not_reach_the_code(monkeypatch):
    secrets = {
        "HF_TOKEN": "hf-1",
        "OPENAI_API_KEY": "sk-2",
        "DATABASE_URL": "postgres://me:pw3@host/db",
        "ODD": "ghp_" + "4" * 36,
    }
    for k, v in (secrets | {"HARMLESS": "yes"}).items():
        monkeypatch.setenv(k, v)
    code = f"""
import os
initial = open('/proc/self/environ').read()
result = [[k for k in {list(secrets)} if k in os.environ], [v for v in {list(secrets.values())} if v in initial],
          os.environ['HARMLESS'], os.environ['ASKED_KEY']]
"""
    with WarmSandbox(env={"ASKED_KEY": "passed on purpose"}) as box:
        assert box.run(code).value == [[], [], "yes", "passed on purpose"]


def test_which_names_look_secret():
    for name in "HF_TOKEN AWS_SECRET_ACCESS_KEY AWS_ACCESS_KEY_ID PGPASSWORD MYSQL_PWD SSH_AUTH_SOCK KAGGLE_KEY GH_PAT".split():
        assert looks_secret(name, ""), name
    for name in "PATH PWD OLDPWD HOME TOKENIZERS_PARALLELISM HF_HOME KEYBOARD LANG PATHEXT OMP_NUM_THREADS".split():
        assert not looks_secret(name, "/some/value"), name


# ---- honesty ---------------------------------------------------------------------------------------
def test_strict_refuses_what_it_cannot_confine():
    with pytest.raises(SandboxError, match="could change files outside.*strict=False"):
        WarmSandbox(_skip=["namespaces", "landlock"])
    with pytest.raises(SandboxError, match="could use the network"):
        WarmSandbox(_skip=["namespaces", "seccomp"])


def test_without_strict_it_runs_and_says_what_is_missing():
    nothing = ["namespaces", "landlock", "seccomp", "privileges"]
    with WarmSandbox(strict=False, _skip=nothing) as box:
        r = box.run("import os\nprint(os.getcwd())")
    assert r.ok and [r.isolation[k] for k in ("network", "filesystem", "processes", "privileges")] == [[]] * 4
    assert set(nothing) <= set(r.isolation["missing"])


def sabotage(monkeypatch, folder, *changes):
    """Let the server run a changed copy of the module."""
    source = Path(sandbox.__file__).read_text()
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    (folder / "sandbox.py").write_text(source)
    monkeypatch.setattr(sandbox, "__file__", str(folder / "sandbox.py"))


def test_protection_that_silently_fails_is_noticed(monkeypatch, tmp_path):
    """The kernel reports success, but files can still be changed: a run finds out by trying."""
    landlock = ('_call("syscall", restrict, ruleset, 0)', "pass")
    mounts = ("REMOUNT | BIND | RDONLY | flags", "REMOUNT | BIND | flags")
    sabotage(monkeypatch, tmp_path, landlock, mounts)
    with pytest.raises(SandboxError, match="could change files"):
        WarmSandbox()
    with WarmSandbox(strict=False) as box:
        assert box.run("").isolation["filesystem"] == []


def test_it_works_where_the_kernel_does_not_list_children(monkeypatch, tmp_path):
    """Some container runtimes have no /proc/PID/task/TID/children; limits then rest on the kernel alone."""
    sabotage(monkeypatch, tmp_path, ("/children", "/no-such-file"))
    with WarmSandbox(limits=Limits(seconds=0.5)) as box:
        assert box.run("result = 1").value == 1
        assert box.run("while True: pass").exit == "timeout"


def test_other_platforms_are_told_what_to_do(monkeypatch):
    monkeypatch.setattr("sys.platform", "darwin")
    with pytest.raises(SandboxError, match="needs Linux.*darwin"):
        WarmSandbox()


def test_probe_reports_what_runs_get():
    with WarmSandbox(strict=False) as box:
        got = box.run("").isolation
    assert {k: SUPPORT[k] for k in got} == got and SUPPORT["strict"] is bool(got["network"] and got["filesystem"])
