import os
import subprocess
import sys
import threading

from evsearch import _parent_watch


def test_parent_pid_from_env():
    assert _parent_watch.parent_pid_from_env({"EVSEARCH_PARENT_PID": "4242"}) == 4242
    for bad in ("", "abc", "1", "0", "-5"):
        assert _parent_watch.parent_pid_from_env({"EVSEARCH_PARENT_PID": bad}) is None
    assert _parent_watch.parent_pid_from_env({}) is None


def test_notices_when_the_process_exits():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    gone = threading.Event()
    try:
        _parent_watch.watch(child.pid, gone.set, interval=0.05)
        assert not gone.wait(0.3), "a running process is not gone"
        child.kill()
        child.wait()
        assert gone.wait(5), "the watcher noticed the process exit"
    finally:
        if child.poll() is None:
            child.kill()


def test_this_process_is_alive():
    assert _parent_watch._Process(os.getpid()).alive()
