"""Background updates turned on and off from the app: the commands it runs, with no real scheduler."""

import subprocess

from evsearch import background


class FakeRunner:
    def __init__(self, answers=None):
        self.calls: list[list[str]] = []
        self.answers = answers or {}

    def __call__(self, command, **_kw):
        self.calls.append(command)
        code, out = self.answers.get(tuple(command[:3]), (0, "enabled\n"))
        return subprocess.CompletedProcess(command, code, out, "")


def test_windows_registers_both_tasks_for_the_saved_folders(tmp_path, monkeypatch):
    import functools

    from evsearch import windows_platform

    monkeypatch.setattr(windows_platform, "build_setup_plan",
                        functools.partial(windows_platform.build_setup_plan, task_xml_path=tmp_path / "evsearch-watch.xml"))
    run = FakeRunner()
    config = tmp_path / "watch_config.json"
    result = background.enable(config_path=config, db_path=tmp_path / "index.db", platform="win32", runner=run)
    creates = [c for c in run.calls if c[1] == "/Create"]
    assert [c[3] for c in creates] == ["evsearch-watch", "evsearch-watch catch-up"]
    assert all(c[-1] == "/F" for c in creates)
    xml = (tmp_path / "evsearch-watch.xml").read_text(encoding="utf-16")
    assert str(config) in xml
    assert result == {"supported": True, "enabled": True}


def test_windows_off_deletes_both_and_reports_off():
    run = FakeRunner({("schtasks", "/Query", "/TN"): (1, "")})
    assert background.disable(platform="win32", runner=run) == {"supported": True, "enabled": False}
    assert [c[3] for c in run.calls if c[1] == "/Delete"] == ["evsearch-watch", "evsearch-watch catch-up"]


def test_linux_enables_the_user_timers(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    run = FakeRunner()
    background.enable(config_path=tmp_path / "c.json", db_path=tmp_path / "i.db", platform="linux", runner=run)
    assert ["systemctl", "--user", "enable", "--now", "evsearch-watch.timer", "evsearch-watch-catchup.timer"] in run.calls
    assert (tmp_path / "systemd" / "user" / "evsearch-watch.timer").is_file()


def test_a_missing_scheduler_reads_as_off_and_mac_is_not_supported():
    def missing(command, **_kw):
        raise FileNotFoundError(command[0])

    assert background.status(platform="linux", runner=missing) == {"supported": True, "enabled": False}
    assert background.status(platform="darwin") == {"supported": False, "enabled": False}
