"""Windows: keep evsearch's local connections to your own account.

Every account on a computer can connect to a local network port. A named pipe has an access
list, so `evsearch serve` listens on one that only your account can open. The launcher's side of
this is ``launcher/src/pipe.rs``.

The llama.cpp helper only listens on a port, so :func:`tcp_peer_pid` lets us check that a
connection really reached our own helper before anything is sent.
"""

from __future__ import annotations

import asyncio
import ctypes as C
import os
import socket
import sys
from ctypes import wintypes as W
from typing import Any, Callable, Optional

#: Overrides the pipe's name, for tests. The launcher reads it too.
PIPE_ENV = "EVSEARCH_PIPE"
_PIPE_REJECT_REMOTE_CLIENTS = 0x00000008
_TOKEN_QUERY = 0x0008
_TOKEN_USER = 1
_TCP_TABLE_OWNER_PID_CONNECTIONS = 4
_ERROR_INSUFFICIENT_BUFFER = 122


class _SecurityAttributes(C.Structure):
    _fields_ = [("length", W.DWORD), ("descriptor", C.c_void_p), ("inherit", W.BOOL)]


class _TcpRow(C.Structure):
    _fields_ = [(name, W.DWORD) for name in
                ("state", "local_addr", "local_port", "remote_addr", "remote_port", "pid")]


def _windows_dlls() -> tuple[Any, Any]:
    kernel32 = C.WinDLL("kernel32", use_last_error=True)
    advapi32 = C.WinDLL("advapi32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = W.HANDLE
    kernel32.CloseHandle.argtypes = [W.HANDLE]
    kernel32.LocalFree.argtypes = [C.c_void_p]
    advapi32.OpenProcessToken.argtypes = [W.HANDLE, W.DWORD, C.POINTER(W.HANDLE)]
    advapi32.GetTokenInformation.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD, C.POINTER(W.DWORD)]
    advapi32.ConvertSidToStringSidW.argtypes = [C.c_void_p, C.POINTER(C.c_void_p)]
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        W.LPCWSTR, W.DWORD, C.POINTER(C.c_void_p), C.c_void_p]
    return kernel32, advapi32


def user_sid() -> str:
    """The security identifier of the account this process runs as."""
    kernel32, advapi32 = _windows_dlls()
    token = W.HANDLE()
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), _TOKEN_QUERY, C.byref(token)):
        raise C.WinError(C.get_last_error())
    try:
        size = W.DWORD()
        advapi32.GetTokenInformation(token, _TOKEN_USER, None, 0, C.byref(size))
        info = C.create_string_buffer(size.value)
        if not advapi32.GetTokenInformation(token, _TOKEN_USER, info, size, C.byref(size)):
            raise C.WinError(C.get_last_error())
        # TOKEN_USER starts with a pointer to the SID.
        sid = C.c_void_p.from_buffer(info)
        text = C.c_void_p()
        if not advapi32.ConvertSidToStringSidW(sid, C.byref(text)):
            raise C.WinError(C.get_last_error())
        try:
            return C.wstring_at(text)
        finally:
            kernel32.LocalFree(text)
    finally:
        kernel32.CloseHandle(token)


def pipe_name() -> str:
    """This account's pipe. Each account gets its own name, so two never collide."""
    return os.environ.get(PIPE_ENV) or rf"\\.\pipe\evsearch-{user_sid()}"


def _private_pipe_server() -> type:
    """asyncio's pipe server, with the one method that creates the pipe replaced.

    asyncio creates it with Windows' default access list, which lets every account read, and in
    message mode. This one names your account as owner and only entry, rejects other computers
    and carries a plain byte stream, which is what HTTP is.
    """
    import _winapi
    from asyncio import windows_events, windows_utils

    _, advapi32 = _windows_dlls()
    sid = user_sid()
    descriptor = C.c_void_p()
    if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        f"O:{sid}D:P(A;;GA;;;{sid})", 1, C.byref(descriptor), None,
    ):
        raise C.WinError(C.get_last_error())
    attributes = _SecurityAttributes(C.sizeof(_SecurityAttributes), descriptor, False)

    class PrivatePipeServer(windows_events.PipeServer):
        secured = False

        def _server_pipe_handle(self, first: bool) -> Any:
            if self.closed():
                return None
            flags = _winapi.PIPE_ACCESS_DUPLEX | _winapi.FILE_FLAG_OVERLAPPED
            if first:
                # Fails if another program already holds the name.
                flags |= _winapi.FILE_FLAG_FIRST_PIPE_INSTANCE
            handle = _winapi.CreateNamedPipe(
                self._address, flags, _PIPE_REJECT_REMOTE_CLIENTS, _winapi.PIPE_UNLIMITED_INSTANCES,
                windows_utils.BUFSIZE, windows_utils.BUFSIZE, 0, C.addressof(attributes),
            )
            pipe = windows_utils.PipeHandle(handle)
            self._free_instances.add(pipe)
            self.secured = True
            return pipe

    return PrivatePipeServer


async def serve_pipe(name: str, protocol_factory: Callable[[], asyncio.BaseProtocol]) -> Any:
    """Listen on a private pipe. Returns a server with ``close()``."""
    from asyncio import windows_events

    loop = asyncio.get_running_loop()
    original = windows_events.PipeServer
    windows_events.PipeServer = _private_pipe_server()
    try:
        # start_serving_pipe never yields, so nothing else sees the swapped class.
        [server] = await loop.start_serving_pipe(protocol_factory, name)  # type: ignore[attr-defined]
    finally:
        windows_events.PipeServer = original
    if not getattr(server, "secured", False):
        server.close()
        raise RuntimeError("This version of Python can't make evsearch's private pipe.")
    return server


def run_server(config: Any, name: str, *, tcp: bool) -> None:
    """Run a uvicorn app on the private pipe, and on ``config``'s network port too if ``tcp``."""
    import uvicorn
    from uvicorn.protocols.http.h11_impl import H11Protocol

    class Server(uvicorn.Server):
        pipe: Any = None

        async def startup(self, sockets: Any = None) -> None:
            if tcp:
                await super().startup(sockets)
            else:
                await self.lifespan.startup()
                if self.lifespan.should_exit:
                    sys.exit(3)
                self.servers = []
                self.started = True
            if self.should_exit:
                return

            def protocol() -> asyncio.Protocol:
                return H11Protocol(config=self.config, server_state=self.server_state,
                                   app_state=self.lifespan.state)

            try:
                self.pipe = await serve_pipe(name, protocol)
            except OSError as exc:
                why = f"Couldn't open the private pipe {name}: another program already holds it ({exc})."
                if tcp:
                    print(f"Warning: {why} Serving the network port only.", file=sys.stderr, flush=True)
                    return
                print(f"{why} Is evsearch already running?", file=sys.stderr, flush=True)
                await self.lifespan.shutdown()
                sys.exit(3)

        async def shutdown(self, sockets: Any = None) -> None:
            if self.pipe is not None:
                self.pipe.close()
            await super().shutdown(sockets)

    try:
        Server(config).run()
    except KeyboardInterrupt:
        pass


def tcp_peer_pid(server_port: int, client_port: int) -> Optional[int]:
    """The process holding the other end of our connection to ``127.0.0.1:server_port``."""
    iphlpapi = C.WinDLL("iphlpapi")
    size = W.DWORD(0)
    for _ in range(8):  # The table can grow between the size call and the read.
        table = C.create_string_buffer(max(size.value, C.sizeof(W.DWORD)))
        error = iphlpapi.GetExtendedTcpTable(
            table, C.byref(size), False, int(socket.AF_INET), _TCP_TABLE_OWNER_PID_CONNECTIONS, 0)
        if error == 0:
            break
        if error != _ERROR_INSUFFICIENT_BUFFER:
            raise C.WinError(error)
    else:
        return None
    count = W.DWORD.from_buffer(table).value
    loopback = int.from_bytes(socket.inet_aton("127.0.0.1"), "little")
    for row in (_TcpRow * count).from_buffer(table, C.sizeof(W.DWORD)):
        if (row.local_addr == loopback and row.remote_addr == loopback
                and socket.ntohs(row.local_port & 0xFFFF) == server_port
                and socket.ntohs(row.remote_port & 0xFFFF) == client_port):
            return int(row.pid)
    return None
