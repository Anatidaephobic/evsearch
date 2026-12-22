"""The private pipe `evsearch serve` listens on in Windows, and the llama-server port check."""

from __future__ import annotations

import ctypes as C
import os
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")

if sys.platform == "win32":
    from ctypes import wintypes as W

    from evsearch import llama_runtime, windows_private

SERVE = "import sys; from evsearch.cli import main; sys.exit(main(sys.argv[1:]))"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(tmp_path, name: str, *extra: str) -> subprocess.Popen:
    env = dict(os.environ, EVSEARCH_PIPE=name)
    args = ["serve", "--db", str(tmp_path / "index.db"), "--state-dir", str(tmp_path / "state"),
            "--watch-config", str(tmp_path / "watch.json"), *extra]
    return subprocess.Popen([sys.executable, "-c", SERVE, *args], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def connect(name: str, proc: subprocess.Popen):
    deadline = time.monotonic() + 90
    while True:
        try:
            return open(name, "r+b", buffering=0)
        except OSError:
            if proc.poll() is not None or time.monotonic() > deadline:
                raise
            time.sleep(0.2)


def health(pipe) -> bytes:
    pipe.write(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
    answer = b""
    while b'"status":"ok"' not in answer:
        chunk = pipe.read(65536)
        assert chunk, answer
        answer += chunk
    return answer


@pytest.fixture
def server(tmp_path):
    name = rf"\\.\pipe\evsearch-test-{uuid.uuid4().hex}"
    proc = start(tmp_path, name)
    try:
        connect(name, proc).close()
        yield name, proc, tmp_path
    finally:
        proc.kill()
        proc.wait(30)


def security_of(pipe) -> str:
    """The pipe's owner and access list, as Windows writes them down."""
    import msvcrt

    advapi32 = C.WinDLL("advapi32")
    advapi32.GetSecurityInfo.argtypes = [W.HANDLE, C.c_int, W.DWORD, C.c_void_p, C.c_void_p,
                                         C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)]
    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
        C.c_void_p, W.DWORD, W.DWORD, C.POINTER(C.c_void_p), C.c_void_p]
    descriptor, text = C.c_void_p(), C.c_void_p()
    handle = msvcrt.get_osfhandle(pipe.fileno())
    assert advapi32.GetSecurityInfo(handle, 6, 0x5, None, None, None, None, C.byref(descriptor)) == 0
    assert advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW(
        descriptor, 1, 0x5, C.byref(text), None)
    return C.wstring_at(text)


def as_windows_writes_it(sddl: str) -> str:
    """Windows shortens some account IDs (the built-in administrator is "LA")."""
    advapi32 = C.WinDLL("advapi32")
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        W.LPCWSTR, W.DWORD, C.POINTER(C.c_void_p), C.c_void_p]
    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
        C.c_void_p, W.DWORD, W.DWORD, C.POINTER(C.c_void_p), C.c_void_p]
    descriptor, text = C.c_void_p(), C.c_void_p()
    assert advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, C.byref(descriptor), None)
    assert advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW(
        descriptor, 1, 0x5, C.byref(text), None)
    return C.wstring_at(text)


def test_only_this_account_is_let_in(server):
    name, proc, _ = server
    sid = windows_private.user_sid()
    with connect(name, proc) as pipe:
        assert security_of(pipe) == as_windows_writes_it(f"O:{sid}D:P(A;;FA;;;{sid})")
        health(pipe)


def test_no_network_port_is_opened(server):
    name, proc, _ = server
    kernel32 = C.WinDLL("kernel32")
    pid = W.DWORD()
    import msvcrt

    with connect(name, proc) as pipe:
        assert kernel32.GetNamedPipeServerProcessId(W.HANDLE(msvcrt.get_osfhandle(pipe.fileno())), C.byref(pid))
    listening = [line.split() for line in subprocess.check_output(["netstat", "-ano", "-p", "TCP"], text=True)
                 .splitlines() if "LISTENING" in line]
    assert not [line for line in listening if line[-1] == str(pid.value)]


def test_callers_without_this_account_are_refused(server):
    """Stand-ins for another account: no identity at all, and ours with its own entry switched off.
    CI also tries a real second account (tests/windows_second_account.ps1)."""
    name, proc, _ = server
    kernel32 = C.WinDLL("kernel32", use_last_error=True)
    advapi32 = C.WinDLL("advapi32", use_last_error=True)
    kernel32.GetCurrentThread.restype = kernel32.GetCurrentProcess.restype = W.HANDLE
    advapi32.ImpersonateAnonymousToken.argtypes = advapi32.ImpersonateLoggedOnUser.argtypes = [W.HANDLE]
    advapi32.OpenProcessToken.argtypes = [W.HANDLE, W.DWORD, C.POINTER(W.HANDLE)]
    advapi32.GetTokenInformation.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD, C.POINTER(W.DWORD)]
    advapi32.CreateRestrictedToken.argtypes = [W.HANDLE, W.DWORD, W.DWORD, C.c_void_p, W.DWORD,
                                               C.c_void_p, W.DWORD, C.c_void_p, C.POINTER(W.HANDLE)]

    class SidAndAttributes(C.Structure):
        _fields_ = [("sid", C.c_void_p), ("attributes", W.DWORD)]

    token, restricted, size = W.HANDLE(), W.HANDLE(), W.DWORD()
    assert advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), 0x000F01FF, C.byref(token))
    advapi32.GetTokenInformation(token, 1, None, 0, C.byref(size))
    info = C.create_string_buffer(size.value)
    assert advapi32.GetTokenInformation(token, 1, info, size, C.byref(size))
    me = SidAndAttributes(SidAndAttributes.from_buffer(info).sid, 0)
    assert advapi32.CreateRestrictedToken(token, 0, 1, C.byref(me), 0, None, 0, None, C.byref(restricted))

    for impersonate, who in ((advapi32.ImpersonateAnonymousToken, kernel32.GetCurrentThread()),
                             (advapi32.ImpersonateLoggedOnUser, restricted)):
        assert impersonate(who)
        try:
            with pytest.raises(PermissionError):
                open(name, "r+b", buffering=0).close()
        finally:
            advapi32.RevertToSelf()


def test_a_second_server_cannot_take_the_name(server):
    name, _, tmp_path = server
    second = start(tmp_path, name)
    try:
        output, _ = second.communicate(timeout=90)
    finally:
        second.kill()
    assert second.returncode == 3
    assert b"another program already holds it" in output


def test_port_is_opened_beside_the_pipe_when_asked(tmp_path):
    name = rf"\\.\pipe\evsearch-test-{uuid.uuid4().hex}"
    port = free_port()
    proc = start(tmp_path, name, "--port", str(port))
    try:
        with connect(name, proc) as pipe:
            health(pipe)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=30) as response:
            assert response.status == 200
    finally:
        proc.kill()
        proc.wait(30)


def test_llama_key_only_goes_to_our_own_helper():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port)) as client:
            assert windows_private.tcp_peer_pid(port, client.getsockname()[1]) == os.getpid()
        # This process is listening, but it isn't the helper the caller started.
        wrong = llama_runtime._ChildConnection("127.0.0.1", port, child_pid=os.getpid() + 1, timeout=10)
        with pytest.raises(llama_runtime.ForeignListener):
            wrong.request("GET", "/health", headers={"Authorization": "Bearer secret"})
        right = llama_runtime._ChildConnection("127.0.0.1", port, child_pid=os.getpid(), timeout=10)
        right.connect()
        right.close()
