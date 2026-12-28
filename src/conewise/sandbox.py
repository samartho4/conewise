"""Run code in an isolated process that starts in milliseconds, because the model is already loaded.

:class:`WarmSandbox` starts one clean Python process, runs ``setup`` in it (import torch, load a model)
and forks that process for every run.  A fork shares the loaded model copy-on-write, so nothing is loaded
twice, and nothing a run does can change what the next run sees::

    caller  --socket-->  server           runs setup once, stays single-threaded, never runs your code
                           `- keeper      one per run: new namespaces, clock, memory and process count
                                |- init   first process of a new PID namespace; when it dies, all in it die
                                `- code   gives up every right it does not need, then runs the code

Every run checks its own confinement before it starts and reports it as ``Result.isolation``.  This is
made to contain the mistakes of an agent.  It is not a boundary against somebody with a kernel exploit,
and a run can read every file that you can read, so put untrusted code in a container or virtual machine
as well.  The isolation needs Linux.
"""

from __future__ import annotations

import atexit
import ctypes
import errno
import faulthandler
import gc
import json
import linecache
import math
import multiprocessing
import os
import re
import select
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
import weakref
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Union

try:
    import fcntl
    import resource
except ImportError:  # Windows, which has no fork() either
    fcntl = resource = None

# This file is also the program of the server process.  It must not import torch before the environment is
# set and should start fast, so it imports nothing else from this package.

EXITS = {
    "ok": "the code ran to its end",
    "error": "the code raised an exception or left with a non-zero status",
    "timeout": "stopped at the wall-clock limit of {seconds:g} s",
    "cpu": "stopped at the limit of {cpu_seconds:g} s of CPU time",
    "memory": "needed more than the {memory_mb} MB that a run may add to the loaded model",
    "processes": "had more than {processes} processes at once",
    "disk": "wrote more than {disk_mb} MB",
    "killed": "died from a signal",
}


@dataclass(frozen=True)
class Limits:
    """What one run may use.  Memory is counted on top of what the warm process already holds."""

    seconds: float = 60.0
    cpu_seconds: Optional[float] = None  # default: seconds x threads
    memory_mb: int = 4096
    disk_mb: int = 1024
    processes: int = 64
    threads: Optional[int] = None  # torch threads; default: OMP_NUM_THREADS or the usable CPUs
    output_bytes: int = 20_000  # kept of stdout and of stderr
    value_bytes: int = 1_000_000


@dataclass
class Result:
    """What a run did.

    ``exit`` is one of :data:`EXITS`; when a limit or a signal ended the run, the last line of ``stderr``
    says so.  ``value`` is what the code left in a variable named ``result``.  ``files`` are the files it
    wrote.  ``startup_ms`` is the time from calling :meth:`WarmSandbox.run` to the first line of the code.
    ``isolation`` lists the mechanisms that confined the ``network``, the ``filesystem``, ``processes``
    (which ones it can see and signal) and ``privileges``, and what was ``missing`` and why.
    """

    ok: bool
    exit: str
    stdout: str
    stderr: str
    value: Any
    files: list[str]
    seconds: float
    startup_ms: float
    isolation: dict


class SandboxError(RuntimeError):
    """The sandbox could not be set up, or this machine cannot confine code."""


def plain(x: Any) -> Any:
    """``default=`` for ``json.dumps``: tensors, arrays, sets, paths and dataclasses as plain data."""
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, (set, frozenset)):
        return sorted(x, key=repr)
    if isinstance(x, Path):
        return str(x)
    if hasattr(x, "__dataclass_fields__") and not isinstance(x, type):
        return {k: getattr(x, k) for k in x.__dataclass_fields__}
    raise TypeError(f"{type(x).__name__} is not JSON serialisable")


def plain_data(x: Any) -> Any:
    """``x`` as strict JSON data.  NaN and infinities become strings, because JSON has no numbers for them."""
    return json.loads(json.dumps(x, default=plain), parse_constant=str)


_SECRET_NAME = re.compile(
    r"TOKEN(?!IZ)|SECRET|PASSW|PASSPHRASE|PASS$|_PASS_|_PWD?$|CREDENTIAL|KEYS?(_|\d|$)|AUTH|COOKIE|(^|_)(PAT|JWT|DSN)(_|$)"
    r"|_SESSION(_|$)|SESSION_ID|WEBHOOK|CONN(ECTION)?_STR|^GIT_CONFIG_(COUNT|KEY|VALUE|PARAMETERS)",
    re.I,  # git needs all or none
)
_SECRET_VALUE = re.compile(
    r"://[^/\s:@]*:[^/\s@]+@|-----BEGIN|\b(hf_|sk-|gh[pousr]_|github_pat_|xox[a-z]-|glpat-|AKIA|eyJ)[\w-]{12,}"
)


def looks_secret(name: str, value: str) -> bool:
    """Whether an environment variable looks like a token, key or password."""
    return bool(_SECRET_NAME.search(name) or _SECRET_VALUE.search(value))


# --------------------------------------------------------------------------------------------------
# Linux, through ctypes
# --------------------------------------------------------------------------------------------------
NEW_MOUNTS, NEW_IPC, NEW_USER, NEW_PIDS, NEW_NET = 0x20000, 0x8000000, 0x10000000, 0x20000000, 0x40000000
RDONLY, NOSUID, NODEV, NOEXEC, REMOUNT, BIND, REC, PRIVATE = 1, 2, 4, 8, 32, 4096, 16384, 1 << 18
SET_PDEATHSIG, SET_SECCOMP, SET_CHILD_SUBREAPER, SET_NO_NEW_PRIVS = 1, 22, 36, 38
UNAVAILABLE = (OSError, AttributeError)  # the kernel refuses, or the C library has no such function


@lru_cache(maxsize=1)
def _libc():
    lib = ctypes.CDLL(None, use_errno=True)
    lib.syscall.restype = ctypes.c_long
    return lib


def _call(name: str, *args) -> int:
    """Call a C library function; ``OSError`` if it returns -1."""
    out = getattr(_libc(), name)(*(ctypes.c_long(a) if isinstance(a, int) else a for a in args))
    if out == -1:
        e = ctypes.get_errno()
        raise OSError(e, f"{name}: {os.strerror(e)}")
    return out


def _mount(source: Optional[str], target: str, kind: Optional[str], flags: int, data: Optional[str] = None) -> None:
    source, target, kind, data = (None if s is None else os.fsencode(s) for s in (source, target, kind, data))
    _call("mount", source, target, kind, flags, data)


def _die_with_parent() -> None:
    _call("prctl", SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)


def _enter_namespaces() -> None:
    """New network and IPC namespaces for this process and a new PID namespace for its children.

    The network namespace has nothing but its own loopback device.  The user namespace is what lets an
    ordinary user do this; root can also do without one.
    """
    kinds, uid, gid = NEW_NET | NEW_IPC | NEW_PIDS, os.geteuid(), os.getegid()
    try:
        _call("unshare", NEW_USER | kinds)
    except OSError as first:
        try:
            _call("unshare", kinds)
            return
        except OSError:
            raise first from None
    for name, text in (("setgroups", "deny"), ("uid_map", f"{uid} {uid} 1"), ("gid_map", f"{gid} {gid} 1")):
        Path("/proc/self", name).write_text(text)


def _loopback_up() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        fcntl.ioctl(s, 0x8914, struct.pack("16sh", b"lo", 1))  # SIOCSIFFLAGS, IFF_UP


def _read_only_mounts(scratch: str, shm_mb: int) -> list[str]:
    """In a new mount namespace, make everything read-only except the returned folders.

    These are ``scratch`` and, where the kernel allows it, a private ``/dev/shm``.  ``/proc`` is replaced
    by one that shows only this run.  Unlike Landlock this also stops chmod, chown and utime.
    """
    _call("unshare", NEW_MOUNTS)
    _mount(None, "/", None, REC | PRIVATE)
    _mount(scratch, scratch, None, BIND)
    writable = [scratch]
    devices = [d for d in ("/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom") if os.path.exists(d)]
    for d in devices:
        _mount(d, d, None, BIND)  # these keep working when device files are switched off below
    for kind, target, data in (("proc", "/proc", None), ("tmpfs", "/dev/shm", f"size={shm_mb}m,mode=1777")):
        if not scratch.startswith(target):
            try:
                _mount(kind, target, kind, NOSUID | NODEV | NOEXEC, data)
                writable += [target] if kind == "tmpfs" else []
            except OSError:
                pass  # containers often forbid it, and it is only a convenience
    with open("/proc/self/mountinfo", errors="surrogateescape") as f:
        mounts = [line.split() for line in f]
    for fields in mounts:
        target = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
        if target in writable:
            continue
        flags = sum(v for k, v in (("nosuid", NOSUID), ("nodev", NODEV), ("noexec", NOEXEC)) if k in fields[5].split(","))
        try:
            _mount(None, target, None, REMOUNT | BIND | RDONLY | flags | (0 if target in devices else NODEV))
        except OSError as e:
            if e.errno not in (errno.EINVAL, errno.ENOENT, errno.ENOTDIR, errno.EACCES):
                raise
            # Covered by another mount, or in a folder we may not enter: the code cannot reach it either.
    return writable


def _landlock(writable: Sequence[str]) -> int:
    """Refuse changes to files outside ``writable`` and signals to outside processes; returns the version."""
    create, add_rule, restrict = 444, 445, 446  # the same on every architecture
    version = _call("syscall", create, None, 0, 1)
    write, truncate = 1 << 1, (version >= 3) << 14
    change = write | sum(1 << i for i in range(4, 13)) | (version >= 2) << 13 | truncate  # 4 to 12: remove and create
    size = 24 if version >= 6 else 16 if version >= 4 else 8
    ruleset = _call("syscall", create, struct.pack("QQQ", change, 0, 0b11)[:size], size, 0)  # 0b11: signals, abstract sockets
    for path in ("/dev/null", *writable):
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        allowed = change if os.path.isdir(path) else write | truncate
        _call("syscall", add_rule, ruleset, 1, struct.pack("=Qi", allowed, fd), 0)
        os.close(fd)
    _call("syscall", restrict, ruleset, 0)
    os.close(ruleset)
    return version


def _only_sockets(families: Sequence[int]) -> None:
    """A seccomp filter that refuses to create sockets of other address ``families``.

    This also closes what a network namespace leaves open: Unix sockets in the file system, such as the one
    of the Docker daemon, and vsock, which reaches the host of a virtual machine.  ``io_uring`` is refused
    because it could create sockets without passing here.
    """
    machine = os.uname().machine
    known = {"x86_64": (0xC000003E, 41), "aarch64": (0xC00000B7, 198)}
    if machine not in known or struct.calcsize("P") != 8:
        raise OSError(errno.ENOSYS, f"seccomp: no filter for {machine}")
    arch, socket_call = known[machine]
    load, equal, at_least, end = 0x20, 0x15, 0x35, 0x06
    steps = [  # operation, operand, where to go if true, where to go if false (None: the next step)
        (load, 4, None, None),  # the instruction set of the caller
        (equal, arch, None, "refuse"),
        (load, 0, None, None),  # the number of the system call
        (at_least, 0x40000000, "refuse", None),  # x32, a second set of numbers on x86-64
        (equal, 425, "refuse", None),  # io_uring_setup
        (equal, socket_call, None, "allow"),
        (load, 16, None, None),  # its first argument
        *((equal, f, "allow", None) for f in families),
        (end, 0x00050000 | errno.EACCES, None, None),
        (end, 0x7FFF0000, None, None),
    ]
    at = {"refuse": len(steps) - 2, "allow": len(steps) - 1}
    code = b"".join(
        struct.pack("HBBI", op, at[yes] - i - 1 if yes else 0, at[no] - i - 1 if no else 0, k)
        for i, (op, k, yes, no) in enumerate(steps)
    )
    buffer = ctypes.create_string_buffer(code, len(code))
    _call("prctl", SET_SECCOMP, 2, struct.pack("HP", len(steps), ctypes.addressof(buffer)), 0, 0)


def _drop_privileges() -> None:
    _call("prctl", SET_NO_NEW_PRIVS, 1, 0, 0, 0)  # setuid programs such as sudo stop working
    _call("capset", ctypes.create_string_buffer(struct.pack("Ii", 0x20080522, 0)), bytes(24))


# --------------------------------------------------------------------------------------------------
# The process that runs the code
# --------------------------------------------------------------------------------------------------
def _confine(job: dict, namespaces: bool) -> dict:
    """Give up what the code does not need.  Returns the protections that are in force."""
    active: dict = {"network": [], "filesystem": [], "processes": [], "privileges": []}
    missing = dict(job["missing"])

    def attempt(name: str, step: Callable, *args) -> Any:
        if name in missing:
            return None
        try:
            out = step(*args)
            return True if out is None else out
        except UNAVAILABLE as e:
            missing[name] = str(e)
            return None

    writable = None
    if namespaces:
        active["network"].append("namespace")
        active["processes"].append("pid namespace")
        attempt("loopback", _loopback_up)
        writable = attempt("mounts", _read_only_mounts, job["scratch"], max(64, job["limits"]["memory_mb"] // 2))
        active["filesystem"] += ["read-only mounts"] if writable else []
    if attempt("privileges", _drop_privileges):
        active["privileges"] += ["no capabilities", "no_new_privs"]
    version = attempt("landlock", _landlock, writable or [job["scratch"]]) or 0
    active["filesystem"] += [f"landlock v{version}"] if version >= 3 else []  # older ones let files be truncated
    active["processes"] += [f"landlock v{version}"] if version >= 6 else []
    harmless = (2, 10, 16) if namespaces else ()  # IPv4, IPv6 and netlink lead nowhere in a new namespace
    active["network"] += ["seccomp"] if attempt("seccomp", _only_sockets, harmless) else []

    # Do not take the kernel's word for it: try.  Connecting a UDP socket sends nothing, it looks for a route.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
        active["network"] = []
    except OSError:
        pass
    try:
        os.close(os.open(job["canary"], os.O_WRONLY))
        active["filesystem"] = []
    except OSError:
        pass
    return active | {"missing": missing}


def open_doors(isolation: dict) -> list[str]:
    """What strict mode insists on and this isolation does not provide."""
    doors = {"network": "code could use the network", "filesystem": "code could change files outside its folder"}
    found = [text for key, text in doors.items() if not isolation.get(key)]
    if isolation.get("network") and "seccomp" not in isolation["network"]:
        found.append("code could use Unix sockets, such as the one of Docker")
    return found


def _limit_resources(job: dict, namespaces: bool) -> None:
    limits, mb = job["limits"], 1 << 20
    memory, spare = limits["memory_mb"] * mb, 64 * mb
    wanted = {
        resource.RLIMIT_CORE: (0, 0),
        resource.RLIMIT_CPU: (math.ceil(job["cpu_seconds"]), math.ceil(job["cpu_seconds"]) + 2),
        resource.RLIMIT_FSIZE: (limits["disk_mb"] * mb, limits["disk_mb"] * mb),
    }
    try:
        with open("/proc/self/status") as f:
            now = {k: int(v.split()[0]) << 10 for k, _, v in (line.partition(":") for line in f) if k in ("VmData", "VmSize")}
        # Private writable memory.  Loaded weights are part of the starting point, whether read or mapped.
        wanted[resource.RLIMIT_DATA] = (now["VmData"] + memory, now["VmData"] + memory + spare)
        # That misses shared memory.  This does not, but threads reserve address space they never use.
        wanted[resource.RLIMIT_AS] = (now["VmSize"] + 2 * memory + job["threads"] * 256 * mb,) * 2
    except OSError:
        pass
    release = [int(x) for x in re.findall(r"\d+", os.uname().release)[:2]]
    if namespaces and os.geteuid() != 0 and release >= [5, 14]:  # root is exempt, older kernels count what you run outside
        wanted[resource.RLIMIT_NPROC] = (limits["processes"] * (job["threads"] + 4),) * 2
    for which, (soft, hard) in wanted.items():
        top = resource.getrlimit(which)[1]
        resource.setrlimit(which, tuple(v if top == resource.RLIM_INFINITY else min(v, top) for v in (soft, hard)))
    os.nice(5)  # the keeper stays responsive
    try:
        Path("/proc/self/oom_score_adj").write_text("1000")  # if the machine runs out of memory, this goes first
    except OSError:
        pass


def _disconnect(keep: int) -> None:
    """Point sockets and writable files that setup left open at ``/dev/null``: they would get around everything else.

    Closing them would free their numbers, and an old file object could then close a file of the code.
    """
    nothing = os.open(os.devnull, os.O_RDONLY)
    for fd in map(int, os.listdir("/dev/fd")):
        try:
            writable = fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY
            if fd > 2 and fd != keep and (writable or stat.S_ISSOCK(os.fstat(fd).st_mode)):
                os.dup2(nothing, fd, inheritable=False)
        except OSError:
            pass  # the descriptor that listed the folder
    os.close(nothing)


_shared: list[tuple[int, int, int, str]] = []  # writable memory that setup shares: start, end, offset in its file, name
SHARED_MB = 64  # copying more than this would make every run start slowly


def _shared_regions() -> list[tuple[int, int, int, str]]:
    """Writable shared memory of this process, except for devices such as a GPU."""
    try:
        with open("/proc/self/maps", errors="surrogateescape") as f:
            lines = [line.rstrip("\n").split(maxsplit=5) for line in f]
    except OSError:
        return []
    runs = {(device, inode) for _, access, _, device, inode, *_ in lines if "x" in access}
    found = []
    for where, access, offset, device, inode, *name in lines:
        name = name[0] if name else ""
        special = not name.startswith("/") or (name.startswith("/dev/") and not name.startswith(("/dev/shm/", "/dev/zero")))
        # libffi can map the same memory twice, once to write code and once to run it: the two belong together
        if access == "rw-s" and not special and (device, inode) not in runs:
            low, high = (int(x, 16) for x in where.split("-"))
            found.append((low, high, int(offset, 16), name))
    return found


def _is_file(name: str) -> bool:
    return not name.startswith(("/dev/", "/memfd:", "/SYSV")) and not name.endswith(" (deleted)") and os.path.isfile(name)


def _copied_mb() -> float:
    """How much of the shared memory a run has to copy.  Mapped files are not read before they are used."""
    return sum(high - low for low, high, _, name in _shared if not _is_file(name)) / 2**20


def _own_shared_memory() -> None:
    """Give this run memory of its own in place of what setup shares, such as shared tensors and the lock of tqdm's bars.

    Otherwise a run could change it for the next one, or be killed while it holds the lock, which would block all later runs.
    The processes that a run starts share its copy.  What it writes to a mapped file stays in memory.
    """
    mmap = _libc().mmap
    mmap.restype, mmap.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, *[ctypes.c_int] * 3, ctypes.c_long]
    read_write, shared, private, fixed, anonymous = 3, 0x01, 0x02, 0x10, 0x20
    memory = os.open("/proc/self/mem", os.O_RDONLY)
    for low, high, offset, name in _shared:
        if _is_file(name):
            fd = os.open(name, os.O_RDONLY)
            at = mmap(low, high - low, read_write, private | fixed, fd, offset)
            os.close(fd)
        else:
            at = low
            for piece in range(low, high, 1 << 21):  # memory for reading it in one go would count against the run's limit
                size = min(high - piece, 1 << 21)
                try:
                    content = os.pread(memory, size, piece)  # where reading it directly could crash, this is an error
                except OSError:
                    break  # not ordinary memory after all
                if mmap(piece, size, read_write, shared | anonymous | fixed, -1, 0) != piece:
                    at = None
                    break
                ctypes.memmove(piece, content, len(content))
        if at != low:
            raise OSError(ctypes.get_errno(), f"cannot copy shared memory: {name}")
    os.close(memory)


def _settle_in(job: dict, offline: bool) -> None:
    """Point the process at its scratch folder, and torch at its threads."""
    temp, threads = os.path.join(job["scratch"], ".tmp"), str(job["threads"])
    os.mkdir(temp)
    os.chdir(job["scratch"])
    tempfile.tempdir = None
    if "__file__" in job["data"]:  # only here, inside: what is in that folder may not run with the rights of setup
        sys.path.insert(0, os.path.dirname(job["data"]["__file__"]))
    os.environ |= {"TMPDIR": temp, "PWD": job["scratch"], "MPLCONFIGDIR": temp}
    os.environ |= {k: threads for k in ONE_THREAD if k.endswith("_THREADS")}
    if offline:  # downloads then fail at once instead of being retried
        os.environ["HF_HUB_OFFLINE"] = "1"
        if "huggingface_hub.constants" in sys.modules:
            sys.modules["huggingface_hub.constants"].HF_HUB_OFFLINE = True
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(job["threads"])
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(line_buffering=True)  # what was printed before a kill is not lost
    faulthandler.enable()  # a crash prints the line it happened in
    signal.signal(signal.SIGUSR2, lambda *_: _flush())  # when time is up, the keeper asks for unfinished lines,
    faulthandler.register(signal.SIGUSR2, chain=True)  # and for the place where the code is


_NO_MEMORY = re.compile(r"MemoryError|bad_alloc|allocate memory")


def _flush() -> None:
    """Write out what the streams still hold."""
    for stream in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
        try:
            stream.flush()
        except Exception:
            pass  # the code closed it, or put something else in its place


def _note(text: str) -> None:
    """Add to stderr, whatever the code did to ``sys.stderr``."""
    _flush()
    data = f"{text}\n".encode("utf-8", "backslashreplace")
    try:
        while data:
            data = data[os.write(2, data) :]
    except OSError:
        pass


def _execute(code: str, scope: dict) -> str:
    """Run the code like a script; returns the reason it ended."""
    name = "<run>"
    linecache.cache[name] = (len(code), None, code.splitlines(True), name)  # tracebacks can show its lines
    try:
        exec(compile(code, name, "exec", dont_inherit=True), scope)
        for t in threading.enumerate():
            if t is not threading.current_thread() and not t.daemon:
                t.join()
        return "ok"
    except SystemExit as e:
        if e.code in (None, 0):
            return "ok"
        _note(f"[sandbox] the code left with status {e.code}" if isinstance(e.code, int) else str(e.code))
        return "error"
    except BaseException as e:
        hard = resource.getrlimit(resource.RLIMIT_DATA)[1]
        resource.setrlimit(resource.RLIMIT_DATA, (hard, hard))  # room to print the traceback
        _note("".join(traceback.format_exception(type(e), e, e.__traceback__.tb_next)).rstrip("\n"))
        known = isinstance(e, MemoryError) or (isinstance(e, (RuntimeError, OSError)) and _NO_MEMORY.search(str(e)))
        return "memory" if known else "error"


def _run_code(job: dict, scope: dict, namespaces: bool, out: int, err: int, report: int) -> None:
    """Everything that happens in the process that runs the code."""
    os.setsid()
    if sys.platform == "linux":
        _die_with_parent()
    os.dup2(out, 1)
    os.dup2(err, 2)
    _disconnect(report)
    if _shared:
        _own_shared_memory()
    _limit_resources(job, namespaces)
    isolation = _confine(job, namespaces)
    refused = open_doors(isolation) if job["strict"] else []

    def tell(line: str) -> None:
        with open(report, "w", closefd=False) as f:
            f.write(line + "\n")

    me = os.getpid()
    scope |= job["data"]
    if not refused:
        _settle_in(job, offline=bool(isolation["network"]))
    tell(json.dumps({"started": time.monotonic(), "isolation": isolation, "refused": refused}))
    if refused:
        return
    ended, value = _execute(job["run"], scope), "null"
    if os.getpid() != me:
        return  # a fork that the code made came out at the end
    if "result" in scope:
        try:
            value = json.dumps(scope["result"], default=plain)
            if len(value) > job["limits"]["value_bytes"]:
                size, value = len(value), "null"
                _note(f"[sandbox] `result` is too large to return ({size:,} bytes); write it to a file")
        except (TypeError, ValueError, RecursionError) as e:
            _note(f"[sandbox] `result` was not returned: {e}")
    _flush()
    _libc().fflush(None)
    tell(f'{{"exit": "{ended}", "value": {value}}}')


# --------------------------------------------------------------------------------------------------
# The keeper
# --------------------------------------------------------------------------------------------------
class _Capture:
    """Keeps the beginning and the end of a stream that may be endless."""

    def __init__(self, limit: int):
        self.half, self.head, self.tail, self.size = limit // 2, b"", b"", 0

    def feed(self, data: bytes) -> None:
        self.size += len(data)
        room = self.half - len(self.head)
        self.head += data[:room]
        self.tail = (self.tail + data[room:])[-self.half :] if self.half else b""

    def text(self) -> str:
        omitted = self.size - len(self.head) - len(self.tail)
        note = f"\n[... {omitted:,} bytes omitted ...]\n".encode() if omitted else b""
        return (self.head + note + self.tail).decode("utf-8", "replace")


def _below(root: int, enough: int) -> list[int]:
    """Processes started by ``root``, directly or not; stops looking once there are more than ``enough``.

    Empty where the kernel does not list children.  The limits that the kernel enforces itself still hold.
    """
    found, queue = [], [root]
    while queue and len(found) <= enough:
        p = queue.pop()
        try:
            for thread in os.listdir(f"/proc/{p}/task"):
                children = [int(x) for x in Path(f"/proc/{p}/task/{thread}/children").read_text().split()]
                found += children
                queue += children
        except OSError:
            pass  # it is gone
    return found


def _memory_mb(pid: int) -> tuple[float, float]:
    """Private and shared memory of a process, without mapped files."""
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return 0.0, 0.0
    private, shared = (re.search(rf"{key}:\s+(\d+) kB", text) for key in ("RssAnon", "RssShmem"))
    return (int(private[1]) / 1024 if private else 0.0, int(shared[1]) / 1024 if shared else 0.0)


def _is_copy(pid: int) -> bool:
    """Whether a process is a copy of the warm one and has not started another program since."""
    try:
        return bool(int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[6]) & 0x40)  # PF_FORKNOEXEC
    except (OSError, ValueError, IndexError):
        return True


def _exact_mb(processes: Sequence[int], base_mb: float) -> Optional[float]:
    """What processes added together, with pages that they share counted once; ``None`` if the kernel does not say."""
    total, copies = 0.0, 0
    for p in processes:
        try:
            found = re.search(r"Pss_Anon:\s+(\d+) kB", Path(f"/proc/{p}/smaps_rollup").read_text())
        except (FileNotFoundError, ProcessLookupError):
            if os.path.exists("/proc/self/smaps_rollup"):
                continue  # this process has ended
            return None
        except OSError:
            return None
        if not found:
            return None  # Linux before 5.4
        total += int(found[1]) / 1024
        copies += _is_copy(p)
    return total - base_mb * copies / (copies + 2)  # the server and the keeper share what was loaded before as well


def _shm_mb(pid: int) -> float:
    """What a run holds in its own /dev/shm."""
    try:
        theirs = f"/proc/{pid}/root/dev/shm"
        if os.stat(theirs).st_dev == os.stat("/dev/shm").st_dev:
            return 0.0
        s = os.statvfs(theirs)
        return (s.f_blocks - s.f_bfree) * s.f_frsize / 2**20
    except OSError:
        return 0.0


def _disk_mb(folder: str) -> float:
    total, queue = 0, [folder]
    while queue:
        try:
            with os.scandir(queue.pop()) as entries:
                for e in entries:
                    total += e.stat(follow_symlinks=False).st_blocks * 512 + 1024  # empty files are not free
                    if e.is_dir(follow_symlinks=False):
                        queue.append(e.path)
        except OSError:
            pass
    return total / 2**20


def _kill(pid: int, sig: int = 9) -> None:  # Windows, where this is only imported, has no signal.SIGKILL
    try:
        os.kill(pid, sig)
    except OSError:
        pass


def _fork(target: Callable, *args) -> int:
    """Call ``target`` in a child process that ends with it."""
    pid = os.fork()
    if pid:
        return pid
    status = 70
    try:
        target(*args)
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        os._exit(status)


def _init() -> None:
    """The first process of the PID namespace: adopts orphans until it is killed."""
    _die_with_parent()
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    os.closerange(0, 1 << 16)
    while True:
        signal.pause()


def _keep(job: dict, scope: dict, caller: socket.socket) -> None:
    """Start the process that runs the code, watch it, and tell the caller what happened."""
    namespaces = "namespaces" not in job["missing"]
    if namespaces:
        _enter_namespaces()
    if sys.platform == "linux":
        _die_with_parent()
        _call("prctl", SET_CHILD_SUBREAPER, 1, 0, 0, 0)  # orphans come to us if there is no init to adopt them
    init = _fork(_init) if namespaces else None
    pipes = [os.pipe() for _ in range(3)]
    code = _fork(_run_code, job, scope, namespaces, *(w for _, w in pipes))
    for _, w in pipes:
        os.close(w)
    reply = _Watch(job, code, init, [r for r, _ in pipes], caller.fileno()).until_the_end()
    caller.sendall(json.dumps(reply).encode() + b"\n")


class _Watch:
    """Follows one run: collects its output, enforces its limits, and leaves nothing of it behind."""

    def __init__(self, job: dict, code: int, init: Optional[int], pipes: Sequence[int], caller: int):
        self.job, self.limits, self.code, self.init = job, job["limits"], code, init
        self.began = self.next_check = self.next_disk_check = time.monotonic()
        self.out, self.err = _Capture(self.limits["output_bytes"]), _Capture(self.limits["output_bytes"])
        self.report = _Capture(2 * self.limits["value_bytes"] + 100_000)
        self.streams, self.poll = dict(zip(pipes, (self.out, self.err, self.report), strict=True)), select.poll()
        for fd in pipes:
            self.poll.register(fd, select.POLLIN)
        try:
            self.end = os.pidfd_open(code)  # readable when the process has ended
            self.poll.register(self.end, select.POLLIN)
        except UNAVAILABLE:
            self.end = None  # Linux before 5.3: noticed a little later
        self.poll.register(caller, 0)  # silent during a run, unless the caller dies
        self.caller, self.alone = caller, False
        self.base_mb, self.copied_mb = _memory_mb(os.getpid())[0], _copied_mb()  # `code` starts as a copy of this process
        self.next_exact = 0.0

    def read(self, wait_ms: int) -> None:
        for fd, _ in self.poll.poll(wait_ms):
            if fd in self.streams:
                data = os.read(fd, 1 << 16)
                if data:
                    self.streams[fd].feed(data)
                else:
                    self.poll.unregister(fd)
                    del self.streams[fd]
            elif fd == self.caller:
                self.alone = True
                self.poll.unregister(fd)

    def exceeded(self) -> Optional[str]:
        """The limit that this run has passed, if any."""
        now, most = time.monotonic(), self.limits["processes"] + (self.init is not None)
        if self.alone or now - self.began > self.job["timeout"]:
            return "timeout"
        processes = _below(os.getpid(), most)
        if len(processes) > most:
            return "processes"
        used = [(*_memory_mb(p), self.base_mb if _is_copy(p) else 0.0) for p in processes]
        private = sum(max(0.0, own - base) for own, _, base in used)
        shared = max(_shm_mb(self.code), max((shared for _, shared, _ in used), default=0.0) - self.copied_mb)
        if private + shared > self.limits["memory_mb"] and now >= self.next_exact:
            if len(processes) > 1 + (self.init is not None):  # pages that they share were counted once for each of them
                exact = _exact_mb(processes, self.base_mb)
                private = private if exact is None else exact
                self.next_exact = now + min(1.0, 5 * (time.monotonic() - now))  # this can be slow with a large model
            if private + shared > self.limits["memory_mb"]:
                return "memory"
        if now > self.next_disk_check:
            self.next_disk_check = now + 0.5
            if _disk_mb(self.job["scratch"]) > self.limits["disk_mb"]:
                return "disk"
        return None

    def kill_all(self) -> None:
        for p in [self.init] if self.init else _below(os.getpid(), 100_000):  # the kernel ends what is below init
            _kill(p)

    def until_the_end(self) -> dict:
        why = None
        while True:
            self.read(50)
            pid, status, usage = os.wait4(self.code, os.WNOHANG)
            if pid:
                break
            if why is None and time.monotonic() >= self.next_check:
                why = self.exceeded()
                self.next_check = time.monotonic() + 0.05
                if why == "timeout":
                    _kill(self.code, signal.SIGUSR2)  # prints where the code is
                    while time.monotonic() < self.next_check + 0.1:
                        self.read(20)
            if why:
                _kill(self.code)
                self.kill_all()
        ended = time.monotonic()
        if self.end is not None:
            self.poll.unregister(self.end)
        while time.monotonic() < ended + 5:  # whatever else it started
            self.kill_all()
            try:
                if os.waitpid(-1, os.WNOHANG) == (0, 0):
                    time.sleep(0.0005)
            except ChildProcessError:
                break
        while self.streams and time.monotonic() < ended + 5:
            self.read(100)
        return self.summary(why, status, usage, ended)

    def summary(self, why: Optional[str], status: int, usage: Any, ended: float) -> dict:
        lines = (self.report.head + self.report.tail).split(b"\n")
        first = json.loads(lines[0]) if len(lines) > 1 else {}  # written before the code ran
        last = _parse(lines[1]) if len(lines) > 2 else {}  # the code could have written this itself
        stderr, sig = self.err.text(), os.WTERMSIG(status) if os.WIFSIGNALED(status) else None
        if why is None:
            if last:
                why = last["exit"]
            elif sig is None:
                why = "error" if os.WEXITSTATUS(status) else "ok"
                if why == "error":
                    stderr = _with_note(stderr, f"the process ended with status {os.WEXITSTATUS(status)}")
            else:
                over = usage.ru_utime + usage.ru_stime > self.job["cpu_seconds"]
                why = "cpu" if sig == signal.SIGXCPU or over else "killed"
            if not last and why != "ok" and _NO_MEMORY.search(stderr[-2000:]):
                why = "memory"
        if why not in ("ok", "error"):
            facts = self.limits | {"seconds": self.job["timeout"], "cpu_seconds": self.job["cpu_seconds"]}
            name = {s.value: f" ({s.name})" for s in signal.Signals}.get(sig, "") if why == "killed" else ""
            stderr = _with_note(stderr, f"{EXITS[why].format(**facts)}{name}")
        started = first.get("started", self.began)
        return {"exit": why, "stdout": self.out.text(), "stderr": stderr, "value": last.get("value"), "started": started,
                "seconds": ended - started, "isolation": first.get("isolation"), "refused": first.get("refused")}  # fmt: skip


def _with_note(stderr: str, note: str) -> str:
    return stderr + ("" if stderr.endswith("\n") or not stderr else "\n") + f"[sandbox] {note}\n"


def _parse(line: bytes) -> dict:
    try:
        out = json.loads(line)
        return out if isinstance(out, dict) and out.get("exit") in EXITS else {}
    except (ValueError, RecursionError):
        return {}


# --------------------------------------------------------------------------------------------------
# The server
# --------------------------------------------------------------------------------------------------
ONE_THREAD = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
ONE_THREAD |= {"TOKENIZERS_PARALLELISM": "false"}


def _extra_threads() -> list[str]:
    """Threads other than this one.  A fork copies the locks they hold, but not the threads."""
    for t in threading.enumerate():
        if type(t).__name__ == "TMonitor":
            t.exit()  # tqdm leaves this one behind to refresh its progress bars, and restarts it if needed
    for _ in range(50):  # pools that were just shut down need a moment
        n = len(os.listdir("/proc/self/task")) if os.path.isdir("/proc/self/task") else threading.active_count()
        if n == 1:
            return []
        time.sleep(0.01)
    names = [t.name for t in threading.enumerate() if t is not threading.main_thread()]
    return names or [f"{n - 1} of a native library"]


def _collapse_pages() -> None:
    """Back our memory with huge pages (Linux 6.1 and later).

    A fork copies the page tables, and huge pages need 512 times fewer entries: with GPT-2 loaded this makes a
    fork about ten times faster.  It is only a request, so failures do not matter.
    """
    huge = 2 << 20
    with open("/proc/self/maps") as f:
        regions = [line.split() for line in f]
    for where, access, *rest in regions:
        low, high = (int(x, 16) for x in where.split("-"))
        low, high = -(-low // huge) * huge, high // huge * huge
        if access == "rw-p" and rest[3:] in ([], ["[heap]"]) and low < high:
            _libc().madvise(ctypes.c_void_p(low), ctypes.c_size_t(high - low), 25)  # MADV_COLLAPSE


def _prefer_fork() -> None:
    """Let ``multiprocessing`` fork by default.  From Python 3.14 on its default is "forkserver", which needs a Unix socket.

    Setup and runs can still choose with ``set_start_method``, which works only once if nothing was chosen before.
    """
    try:
        default = multiprocessing.context._default_context
        if default.get_start_method(allow_none=True) != "spawn":  # which setup must have chosen
            default._default_context, default._actual_context = multiprocessing.get_context("fork"), None
    except AttributeError:  # another version of Python
        multiprocessing.set_start_method("fork", force=True)


def _set_up(source: str, scope: dict, secrets: dict) -> dict:
    """Run trusted code.  Only this code sees ``secrets`` in its environment, and no run does."""
    global _shared
    before = {k: os.environ[k] for k in secrets if k in os.environ}
    os.environ |= secrets
    try:
        exec(compile(source, "<setup>", "exec", dont_inherit=True), scope)
    except BaseException:
        return {"error": traceback.format_exc()}
    finally:
        for k in secrets:
            os.environ.pop(k, None)
        os.environ |= before
    if sys.platform == "linux":
        _prefer_fork()
        _shared = _shared_regions()
        if _copied_mb() > SHARED_MB:
            why = f"setup made {_copied_mb():,.0f} MB of shared memory (share_memory_()), which every run would have to copy"
            return {"error": f"{why}.  Use ordinary tensors: runs get those without a copy.\n"}
    threads = _extra_threads()
    if threads:
        return {"error": f"setup left threads running, which makes forking unsafe: {', '.join(threads)}\n"}
    gc.collect()
    gc.freeze()  # the garbage collector would otherwise write to every page, which copies it
    try:
        _collapse_pages()
    except UNAVAILABLE:
        pass
    return {}


def _namespaces_refused() -> Optional[str]:
    """Try namespaces in a child: a process that entered them half-way could not go back."""
    reader, writer = os.pipe()

    def attempt() -> None:
        try:
            _enter_namespaces()
            os.waitpid(_fork(os.getpid), 0)
        except UNAVAILABLE as e:
            os.write(writer, (str(e) or type(e).__name__).encode())

    child = _fork(attempt)
    os.close(writer)
    reason = os.read(reader, 1000).decode()
    os.close(reader)
    os.waitpid(child, 0)
    return reason or None


def _serve(caller: socket.socket) -> None:
    """Answer requests until the caller is gone."""
    requests = caller.makefile("rb")
    config = json.loads(requests.readline())
    sys.path[:], sys.argv[:] = config["path"], [""]
    missing = {name: "switched off" for name in config["skip"]}
    reason = missing.get("namespaces") or _namespaces_refused()
    missing |= {"namespaces": reason, "mounts": "needs namespaces"} if reason else {}
    main = sys.modules["__main__"] = types.ModuleType("__main__")
    if config["temporary"]:
        parent = os.getppid()  # the caller deletes this folder itself, unless it is killed
        atexit.register(lambda: os.getppid() == parent or shutil.rmtree(config["temporary"], ignore_errors=True))
    for line in requests:
        job = json.loads(line)
        if "setup" in job:
            caller.sendall(json.dumps(_set_up(job["setup"], main.__dict__, job["secrets"])).encode() + b"\n")
            continue
        main.__dict__.pop("result", None)
        sys.stdout.flush()
        sys.stderr.flush()
        keeper = _fork(_keep, job | {"missing": missing}, main.__dict__, caller)
        if os.waitpid(keeper, 0)[1] != 0:
            caller.sendall(json.dumps({"lost": "the process that watches a run died"}).encode() + b"\n")


# --------------------------------------------------------------------------------------------------
# The caller
# --------------------------------------------------------------------------------------------------
class WarmSandbox:
    """A warm process that runs ``setup`` once and is forked for every :meth:`run`.

    >>> with WarmSandbox("import conewise as cw; m = cw.load('gpt2')") as box:
    ...     box.run("result = m.n_layers").value
    12

    ``setup`` is Python source; the names it defines are in scope of every run.  It is trusted: it runs with
    your rights and the network.  Neither it nor a run sees environment variables that look like secrets,
    unless you pass them in ``env``.  What you pass in ``setup_env``, such as ``{"HF_TOKEN": ...}``, is there
    for setup only.  With ``strict`` (the default) nothing runs unless the network, Unix sockets and changes
    to files can be confined; ``strict=False`` runs with what there is.  The files that runs write stay in
    ``workdir``, one folder per run; without ``workdir`` they are deleted by :meth:`close`.
    """

    def __init__(self, setup: str = "", limits: Optional[Limits] = None, strict: bool = True, *,
                 workdir: Union[str, Path, None] = None, env: Optional[dict] = None, setup_env: Optional[dict] = None,
                 _skip: Sequence[str] = ()):  # fmt: skip
        # `_skip` names protections to do without, so that tests can check each of the others on its own
        if not hasattr(os, "fork") or (strict and sys.platform != "linux"):
            raise SandboxError(f"confining code needs Linux, and this is {sys.platform}; use a Linux container or machine")
        self.limits, self.strict = limits or Limits(), strict
        self._env, self._setup_env, self._skip, self._setups = env or {}, setup_env or {}, list(_skip), []
        self._temporary = workdir is None
        self.workdir = Path(tempfile.mkdtemp(prefix="conewise-box-") if workdir is None else workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._lock, self._count, self._stop = threading.Lock(), 0, None
        self._start()
        self.setup(setup)

    # ---- the server process --------------------------------------------------------------------
    def _start(self) -> None:
        if self._stop is not None:
            self._stop.detach()
            self._log_file.unlink(missing_ok=True)
        began = time.monotonic()
        ours, theirs = socket.socketpair()
        env = {k: v for k, v in os.environ.items() if not looks_secret(k, v)} | ONE_THREAD | self._env
        fd, name = tempfile.mkstemp(prefix=".setup-", suffix=".log", dir=self.workdir)
        self._log_file = Path(name)
        with open(fd, "wb") as log:
            self._server = subprocess.Popen(
                [sys.executable, "-I", "-X", "utf8", os.path.abspath(__file__), str(theirs.fileno())], env=env,
                pass_fds=[theirs.fileno()], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
            )  # fmt: skip
        theirs.close()
        self._socket, self._replies = ours, ours.makefile("rb")
        self._stop = weakref.finalize(
            self, _stop, self._server, ours, self._log_file, self.workdir if self._temporary else None
        )
        config = {"path": [p or os.getcwd() for p in sys.path], "skip": self._skip}
        config["temporary"] = str(self.workdir) if self._temporary else None
        self._socket.sendall(json.dumps(config).encode() + b"\n")
        self.isolation = self._run("", 30.0, strict=False).isolation
        doors = open_doors(self.isolation)
        if self.strict and doors:
            self.close()
            why = "; ".join(f"{k}: {v}" for k, v in self.isolation["missing"].items())
            raise SandboxError(
                f"this machine cannot confine code: {' and '.join(doors)} ({why}). "
                "Pass strict=False (--no-strict on the command line) to run it anyway, for example in a container that is "
                "itself the boundary."
            )
        for source in self._setups:
            self._warm(source)
        self.warm_seconds = time.monotonic() - began

    def _ask(self, message: dict, timeout: Optional[float] = None) -> dict:
        line = b""
        text = json.dumps(message).encode() + b"\n"
        try:
            self._socket.settimeout(timeout)
            self._socket.sendall(text)
            line = self._replies.readline()
        except OSError:
            pass
        finally:
            if not line:  # also when interrupted: a late answer must not be taken for the next one
                _end(self._server, self._socket)
        if not line:
            raise SandboxError(f"the warm process is gone; the next run starts a new one. {self._log()}")
        return json.loads(line)

    def _log(self) -> str:
        try:
            text = self._log_file.read_text(errors="replace")[-2000:]
        except OSError:  # close() was called at the same time
            return ""
        return f"Its last output:\n{text}" if text.strip() else ""

    def _warm(self, source: str) -> None:
        error = self._ask({"setup": source, "secrets": self._setup_env}).get("error")
        if error:
            raise SandboxError(f"setup failed:\n{error}{self._log()}")

    def setup(self, source: str) -> None:
        """Run more trusted source in the warm process; later runs see the names it defines."""
        with self._lock:
            began = time.monotonic()
            try:
                self._warm(source)
            except SandboxError:
                if not self._setups:
                    self.close()
                raise
            self._setups.append(source)
            self.warm_seconds += time.monotonic() - began

    # ---- runs ----------------------------------------------------------------------------------
    def run(self, code: str, timeout: Optional[float] = None, data: Optional[dict] = None) -> Result:
        """Run ``code`` in a fresh fork, with the JSON values in ``data`` in scope under their names.

        If ``data`` has a ``__file__``, the code can import modules from the folder of that file, like a script.
        What goes wrong in the code is in the :class:`Result`, not raised.
        """
        with self._lock:
            if not self._stop.alive:
                raise SandboxError("this sandbox is closed")
            if self._server.poll() is not None:
                self._start()
            return self._run(code, self.limits.seconds if timeout is None else timeout, self.strict, data)

    def _run(self, code: str, timeout: float, strict: bool, data: Optional[dict] = None) -> Result:
        asked = time.monotonic()
        while True:
            scratch = self.workdir / f"run-{self._count:04d}"
            try:
                scratch.mkdir()
                break
            except FileExistsError:  # from an earlier run, or from another sandbox that uses the same folder
                self._count += 1
        threads = self.limits.threads or _threads()
        job = {"run": code, "data": data or {}, "timeout": timeout, "strict": strict, "scratch": str(scratch),
               "threads": threads, "cpu_seconds": self.limits.cpu_seconds or timeout * threads + 1,
               "limits": asdict(self.limits), "canary": str(self._log_file)}  # fmt: skip
        try:
            reply = self._ask(job, timeout + 30)
        finally:
            shutil.rmtree(scratch / ".tmp", ignore_errors=True)
            files = _files(scratch)
            if not files:
                shutil.rmtree(scratch, ignore_errors=True)
        if not reply.get("isolation"):
            raise SandboxError(f"{reply.get('lost', 'the run could not be prepared')}. {reply.get('stderr', '')}{self._log()}")
        if reply["refused"]:
            raise SandboxError(f"refused to run: {' and '.join(reply['refused'])} ({reply['isolation']['missing']})")
        return Result(
            ok=reply["exit"] == "ok", exit=reply["exit"], stdout=reply["stdout"], stderr=reply["stderr"], value=reply["value"],
            files=files, seconds=reply["seconds"], startup_ms=(reply["started"] - asked) * 1e3, isolation=reply["isolation"],
        )  # fmt: skip

    def close(self) -> None:
        """End the warm process and, without ``workdir``, delete what the runs wrote."""
        self._stop()

    def __enter__(self) -> WarmSandbox:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _end(server: subprocess.Popen, sock: socket.socket) -> None:
    """Hang up, wait until the keeper has ended what its run started, and kill the server."""
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    end = time.monotonic() + 3
    while server.poll() is None and _below(server.pid, 0) and time.monotonic() < end:
        time.sleep(0.005)
    server.kill()
    server.wait()


def _stop(server: subprocess.Popen, sock: socket.socket, log: Path, folder: Optional[Path]) -> None:
    _end(server, sock)
    sock.close()
    log.unlink(missing_ok=True)
    if folder is not None:
        shutil.rmtree(folder, ignore_errors=True)


def _threads() -> int:
    asked = os.environ.get("OMP_NUM_THREADS", "").split(",")[0]
    if asked.isdigit() and int(asked):
        return int(asked)
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def _files(folder: Path) -> list[str]:
    """Regular files below ``folder``.  Links are left out: they could point anywhere."""
    paths = (os.path.join(where, name) for where, _, names in os.walk(folder) for name in names)
    return sorted(p for p in paths if stat.S_ISREG(os.lstat(p).st_mode))


def probe() -> dict:
    """What this machine supports, found out by running an empty program: see ``Result.isolation``."""
    about = {"platform": sys.platform, "kernel": os.uname().release if hasattr(os, "uname") else None}
    try:
        with WarmSandbox(strict=False) as box:
            return about | {"strict": not open_doors(box.isolation)} | box.isolation
    except SandboxError as e:
        return about | {"strict": False, "missing": {"sandbox": str(e)}}


if __name__ == "__main__":
    _serve(socket.socket(fileno=int(sys.argv[1])))
