//! Windows: reach `evsearch serve` over its private named pipe instead of a network port.
//!
//! Every account on a computer can connect to a port. The pipe's access list lets in only the
//! account that started the server (see `src/evsearch/windows_private.py`). This side checks that
//! the pipe belongs to this account before sending anything, so another account that took the
//! name first gets nothing.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::ffi::OsStrExt as _;
use std::os::windows::fs::OpenOptionsExt as _;
use std::os::windows::io::{AsRawHandle as _, FromRawHandle as _, OwnedHandle};
use std::ptr::{null, null_mut};
use std::time::{Duration, Instant};

use ureq::unversioned::transport::{Buffers, ConnectionDetails, Connector, LazyBuffers, NextTimeout, Transport};
use windows_sys::Win32::Foundation::{
    ERROR_ACCESS_DENIED, ERROR_BROKEN_PIPE, ERROR_IO_PENDING, ERROR_PIPE_BUSY, ERROR_PIPE_NOT_CONNECTED,
    GetLastError, HANDLE, LocalFree, WAIT_OBJECT_0,
};
use windows_sys::Win32::Security::Authorization::{ConvertSidToStringSidW, GetSecurityInfo, SE_KERNEL_OBJECT};
use windows_sys::Win32::Security::{
    EqualSid, GetTokenInformation, OWNER_SECURITY_INFORMATION, PSID, TOKEN_QUERY, TOKEN_USER, TokenUser,
};
use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_OVERLAPPED, ReadFile, SECURITY_IDENTIFICATION, WriteFile};
use windows_sys::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
use windows_sys::Win32::System::Pipes::{PeekNamedPipe, WaitNamedPipeW};
use windows_sys::Win32::System::Threading::{
    CreateEventW, GetCurrentProcess, INFINITE, OpenProcessToken, WaitForSingleObject,
};

/// Overrides the pipe's name, for tests. The server reads it too.
const NAME_ENV: &str = "EVSEARCH_PIPE";
/// How long to wait for a free pipe instance when other requests hold them all.
const BUSY_WAIT: Duration = Duration::from_secs(3);

/// Another account holds the pipe's name. Nothing was sent to it.
#[derive(Debug)]
pub struct Refused;

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Another Windows account is holding evsearch's private connection, so nothing was sent to it.")
    }
}

impl std::error::Error for Refused {}

/// The `TOKEN_USER` of this process, as the bytes Windows filled in.
fn my_token_user() -> io::Result<Vec<u64>> {
    unsafe {
        let mut token: HANDLE = null_mut();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 {
            return Err(io::Error::last_os_error());
        }
        let token = OwnedHandle::from_raw_handle(token);
        let mut size = 0u32;
        GetTokenInformation(token.as_raw_handle(), TokenUser, null_mut(), 0, &mut size);
        // u64s, so the pointer inside TOKEN_USER is aligned.
        let mut info = vec![0u64; (size as usize).div_ceil(8)];
        if GetTokenInformation(token.as_raw_handle(), TokenUser, info.as_mut_ptr().cast(), size, &mut size) == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(info)
    }
}

fn sid_of(info: &[u64]) -> PSID {
    unsafe { (*info.as_ptr().cast::<TOKEN_USER>()).User.Sid }
}

fn my_sid_string() -> io::Result<String> {
    let info = my_token_user()?;
    unsafe {
        let mut text: *mut u16 = null_mut();
        if ConvertSidToStringSidW(sid_of(&info), &mut text) == 0 {
            return Err(io::Error::last_os_error());
        }
        let length = (0..).take_while(|&i| *text.add(i) != 0).count();
        let sid = String::from_utf16_lossy(std::slice::from_raw_parts(text, length));
        LocalFree(text.cast());
        Ok(sid)
    }
}

/// This account's pipe.
pub fn name() -> io::Result<String> {
    match std::env::var(NAME_ENV) {
        Ok(name) if !name.is_empty() => Ok(name),
        _ => Ok(format!(r"\\.\pipe\evsearch-{}", my_sid_string()?)),
    }
}

fn refused() -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, Refused)
}

fn check_owner(pipe: &File) -> io::Result<()> {
    let me = my_token_user()?;
    unsafe {
        let mut owner: PSID = null_mut();
        let mut descriptor = null_mut();
        let error = GetSecurityInfo(
            pipe.as_raw_handle(),
            SE_KERNEL_OBJECT,
            OWNER_SECURITY_INFORMATION,
            &mut owner,
            null_mut(),
            null_mut(),
            null_mut(),
            &mut descriptor,
        );
        if error != 0 {
            return Err(io::Error::from_raw_os_error(error as i32));
        }
        let mine = EqualSid(owner, sid_of(&me)) != 0;
        LocalFree(descriptor);
        if mine { Ok(()) } else { Err(refused()) }
    }
}

/// Opens the pipe, and makes sure it's this account's before handing it over.
fn open(name: &str, busy_wait: Duration) -> io::Result<File> {
    let wide: Vec<u16> = std::ffi::OsStr::new(name).encode_wide().chain(Some(0)).collect();
    let deadline = Instant::now() + busy_wait;
    loop {
        let opened = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(FILE_FLAG_OVERLAPPED)
            // The other end may only learn who we are, never act as us.
            .security_qos_flags(SECURITY_IDENTIFICATION)
            .open(name);
        match opened {
            Ok(pipe) => {
                check_owner(&pipe)?;
                return Ok(pipe);
            }
            Err(err) if err.raw_os_error() == Some(ERROR_PIPE_BUSY as i32) && Instant::now() < deadline => unsafe {
                WaitNamedPipeW(wide.as_ptr(), 100);
            },
            Err(err) if err.raw_os_error() == Some(ERROR_ACCESS_DENIED as i32) => return Err(refused()),
            Err(err) => return Err(err),
        }
    }
}

/// One overlapped read or write, given up after `wait`. Plain pipe reads can't time out.
///
/// The buffer `start` uses must stay alive until this returns; it always waits for Windows to
/// be done with it, also after giving up.
fn overlapped(
    pipe: &File,
    wait: Option<Duration>,
    start: impl FnOnce(HANDLE, *mut OVERLAPPED) -> i32,
) -> io::Result<usize> {
    let handle = pipe.as_raw_handle();
    unsafe {
        let event = CreateEventW(null(), 1, 0, null());
        if event.is_null() {
            return Err(io::Error::last_os_error());
        }
        let event = OwnedHandle::from_raw_handle(event);
        let mut state: OVERLAPPED = std::mem::zeroed();
        state.hEvent = event.as_raw_handle();
        if start(handle, &mut state) == 0 && GetLastError() != ERROR_IO_PENDING {
            return Err(io::Error::last_os_error());
        }
        let millis = wait.map_or(INFINITE, |w| w.as_millis().min(u128::from(INFINITE - 1)) as u32);
        let timed_out = WaitForSingleObject(event.as_raw_handle(), millis) != WAIT_OBJECT_0;
        if timed_out {
            CancelIoEx(handle, &state);
        }
        let mut done = 0u32;
        if GetOverlappedResult(handle, &state, &mut done, 1) != 0 {
            Ok(done as usize)
        } else if timed_out {
            Err(io::ErrorKind::TimedOut.into())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

fn read(pipe: &File, buf: &mut [u8], wait: Option<Duration>) -> io::Result<usize> {
    let length = buf.len().min(u32::MAX as usize) as u32;
    let result = overlapped(pipe, wait, |handle, state| unsafe {
        ReadFile(handle, buf.as_mut_ptr(), length, null_mut(), state)
    });
    match result {
        // The server closed its end.
        Err(err) if matches!(err.raw_os_error(), Some(code) if code == ERROR_BROKEN_PIPE as i32 || code == ERROR_PIPE_NOT_CONNECTED as i32) => Ok(0),
        other => other,
    }
}

fn write_all(pipe: &File, mut buf: &[u8], wait: Option<Duration>) -> io::Result<()> {
    while !buf.is_empty() {
        let length = buf.len().min(u32::MAX as usize) as u32;
        let written = overlapped(pipe, wait, |handle, state| unsafe {
            WriteFile(handle, buf.as_ptr(), length, null_mut(), state)
        })?;
        if written == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        buf = &buf[written..];
    }
    Ok(())
}

fn ureq_error(err: io::Error, timeout: NextTimeout) -> ureq::Error {
    if err.kind() == io::ErrorKind::TimedOut {
        ureq::Error::Timeout(timeout.reason)
    } else if err.get_ref().is_some_and(|inner| inner.is::<Refused>()) {
        ureq::Error::Other(Box::new(Refused))
    } else {
        ureq::Error::Io(err)
    }
}

/// Connects a ureq agent to the pipe, whatever address the request names.
#[derive(Debug, Default)]
pub struct PipeConnector;

impl Connector for PipeConnector {
    type Out = PipeTransport;

    fn connect(&self, details: &ConnectionDetails, _: Option<()>) -> Result<Option<PipeTransport>, ureq::Error> {
        let timeout = details.timeout;
        let busy_wait = timeout.not_zero().map_or(BUSY_WAIT, |left| BUSY_WAIT.min(*left));
        let pipe = name().and_then(|name| open(&name, busy_wait)).map_err(|e| ureq_error(e, timeout))?;
        let buffers = LazyBuffers::new(details.config.input_buffer_size(), details.config.output_buffer_size());
        Ok(Some(PipeTransport { pipe, buffers }))
    }
}

pub struct PipeTransport {
    pipe: File,
    buffers: LazyBuffers,
}

impl std::fmt::Debug for PipeTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PipeTransport")
    }
}

impl Transport for PipeTransport {
    fn buffers(&mut self) -> &mut dyn Buffers {
        &mut self.buffers
    }

    fn transmit_output(&mut self, amount: usize, timeout: NextTimeout) -> Result<(), ureq::Error> {
        let wait = timeout.not_zero().map(|t| *t);
        write_all(&self.pipe, &self.buffers.output()[..amount], wait).map_err(|e| ureq_error(e, timeout))
    }

    fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, ureq::Error> {
        let wait = timeout.not_zero().map(|t| *t);
        let count = read(&self.pipe, self.buffers.input_append_buf(), wait).map_err(|e| ureq_error(e, timeout))?;
        self.buffers.input_appended(count);
        Ok(count > 0)
    }

    fn is_open(&mut self) -> bool {
        let mut waiting = 0u32;
        let alive = unsafe {
            PeekNamedPipe(self.pipe.as_raw_handle(), null_mut(), 0, null_mut(), &mut waiting, null_mut())
        };
        // Bytes nobody asked for would spoil the next answer.
        alive != 0 && waiting == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_pipe_is_not_found() {
        let err = open(r"\\.\pipe\evsearch-test-nobody-serves-this", Duration::ZERO).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn the_pipe_is_named_after_this_account() {
        assert!(my_sid_string().unwrap().starts_with("S-1-"));
    }
}
