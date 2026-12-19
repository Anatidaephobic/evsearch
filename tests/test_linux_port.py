"""Linux support: platform-independent pieces, testable on any OS, plus Linux-only checks.

The readers take a fake ``/sys`` tree, and the systemd units are plain text, so
most of this runs everywhere. Tests marked ``linux_only`` use getdents64,
fstatfs, /proc and the real helper, and run on Linux (and in Linux CI).
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import sys
from pathlib import Path, PurePosixPath

import pytest

from evsearch import _watch_cpu, _watch_dir, fs_guards, linux_platform, portable_helper

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux")


# --- CPU ticks ----------------------------------------------------------------------

def test_proc_stat_maps_onto_mach_tick_order() -> None:
    line = "cpu  100 5 30 900 70 2 3 4 0 0"
    # user, system + irq + softirq + steal, idle + iowait, nice
    assert _watch_cpu.linux_ticks_from_proc_stat(line) == (100, 39, 970, 5)
    assert _watch_cpu.linux_ticks_from_proc_stat("cpu  1 2 3") is None  # too short
    assert _watch_cpu.linux_ticks_from_proc_stat("cpu0 1 2 3 4 5 6 7 8") is None  # a single core
    big = 1 << 40
    assert _watch_cpu.linux_ticks_from_proc_stat(f"cpu {big} 0 0 0 0")[0] == big & 0xFFFFFFFF


@linux_only
def test_linux_cpu_sampler_reads_proc_stat() -> None:
    ticks = _watch_cpu._read_host_ticks()
    assert ticks is not None and sum(ticks) > 0
    sampler = _watch_cpu.CpuBusySampler()
    fraction = sampler.sample(os.cpu_count() or 1)
    assert fraction is None or 0.0 <= fraction <= 1.0


# --- power, thermal and idle ------------------------------------------------------------

def _supply(root: Path, name: str, **fields: str) -> None:
    folder = root / "class" / "power_supply" / name
    folder.mkdir(parents=True)
    for key, value in fields.items():
        (folder / key).write_text(value + "\n")


def _zone(root: Path, index: int, temp: int, *trips: tuple[str, int]) -> None:
    folder = root / "class" / "thermal" / f"thermal_zone{index}"
    folder.mkdir(parents=True)
    (folder / "temp").write_text(f"{temp}\n")
    for n, (kind, value) in enumerate(trips):
        (folder / f"trip_point_{n}_type").write_text(kind + "\n")
        (folder / f"trip_point_{n}_temp").write_text(f"{value}\n")


def test_laptop_on_battery_and_on_ac(tmp_path: Path) -> None:
    _supply(tmp_path, "AC", type="Mains", online="0")
    _supply(tmp_path, "BAT0", type="Battery", status="Discharging", scope="System")
    _supply(tmp_path, "hidpp_battery_0", type="Battery", status="Discharging", scope="Device")
    assert linux_platform.on_battery_from_supplies(linux_platform.read_power_supplies(tmp_path))
    (tmp_path / "class" / "power_supply" / "AC" / "online").write_text("1\n")
    assert not linux_platform.on_battery_from_supplies(linux_platform.read_power_supplies(tmp_path))


def test_desktops_and_peripheral_batteries_are_never_on_battery(tmp_path: Path) -> None:
    assert not linux_platform.on_battery_from_supplies([])
    assert not linux_platform.on_battery_from_supplies(
        [{"type": "Battery", "status": "Discharging", "scope": "Device"}])  # a wireless mouse
    assert not linux_platform.on_battery_from_supplies([{"type": "Battery", "status": "Charging"}])
    assert linux_platform.read_power_supplies(tmp_path / "missing") == []


def test_low_power_follows_the_platform_profile() -> None:
    assert linux_platform.low_power_from_profile("low-power\n")
    assert not linux_platform.low_power_from_profile("balanced")
    assert not linux_platform.low_power_from_profile(None)


def test_thermal_state_uses_each_zones_own_trip_points(tmp_path: Path) -> None:
    _zone(tmp_path, 0, 45_000, ("passive", 85_000), ("critical", 105_000))
    _zone(tmp_path, 1, 50_000, ("passive", 0))  # placeholder trip some firmware reports
    zones = linux_platform.read_thermal_zones(tmp_path)
    assert linux_platform.thermal_state_from_zones(zones) == "nominal"
    assert linux_platform.thermal_state_from_zones([(86_000, [("passive", 85_000)])]) == "fair"
    assert linux_platform.thermal_state_from_zones([(95_000, [("passive", 85_000), ("hot", 95_000)])]) == "serious"
    assert linux_platform.thermal_state_from_zones([(105_000, [("critical", 105_000)])]) == "critical"
    # Serious and critical hold Watch, as on macOS.
    assert fs_guards.evaluate_throttle(False, "serious", False).hold


def test_system_telemetry_reads_a_fake_sys_tree(tmp_path: Path) -> None:
    _supply(tmp_path, "BAT1", type="Battery", status="Discharging")
    (tmp_path / "firmware" / "acpi").mkdir(parents=True)
    (tmp_path / "firmware" / "acpi" / "platform_profile").write_text("low-power\n")
    _zone(tmp_path, 0, 100_000, ("hot", 99_000))
    t = linux_platform.system_telemetry(tmp_path, idle=lambda: 12.5)
    assert (t.on_battery, t.low_power, t.thermal_state, t.hid_idle_seconds) == (True, True, "serious", 12.5)
    assert t.num_cores >= 1 and t.non_self_cpu_load is None


def test_gdbus_idle_reply_parsing() -> None:
    assert linux_platform.parse_gdbus_idle("(uint64 12345,)\n") == 12.345
    assert linux_platform.parse_gdbus_idle("(7,)") == 0.007
    assert linux_platform.parse_gdbus_idle("Error: GDBus.Error:org.freedesktop.DBus.Error.ServiceUnknown") is None


def test_idle_is_unknown_without_gnome_or_x11(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(linux_platform.shutil, "which", lambda name: None)
    reader = linux_platform.IdleReader(env={})
    assert reader() is None and reader.name == "unknown"


@linux_only
def test_real_telemetry_on_this_machine() -> None:
    t = linux_platform.system_telemetry()
    assert t.thermal_state in {"nominal", "fair", "serious", "critical"}
    assert isinstance(t.on_battery, bool) and isinstance(t.low_power, bool)
    assert t.hid_idle_seconds is None or t.hid_idle_seconds >= 0


@linux_only
@pytest.mark.skipif(shutil.which("Xvfb") is None, reason="Xvfb not installed")
def test_x11_idle_from_a_virtual_display(tmp_path: Path) -> None:
    import subprocess
    import time

    pytest.importorskip("ctypes.util")
    import ctypes.util

    if not ctypes.util.find_library("Xss"):
        pytest.skip("libXss not installed")
    display = ":97"
    server = subprocess.Popen(["Xvfb", display, "-nolisten", "tcp"], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
    try:
        reader = None
        for _ in range(50):
            try:
                reader = linux_platform._X11Idle(display)
                break
            except OSError:
                time.sleep(0.1)
        assert reader is not None
        idle = reader()
        assert idle is not None and idle >= 0
    finally:
        server.terminate()
        server.wait(timeout=10)


# --- Documents ------------------------------------------------------------------------

def test_documents_dir_follows_xdg_user_dirs(tmp_path: Path) -> None:
    home = tmp_path / "home"
    config = home / ".config"
    config.mkdir(parents=True)
    assert linux_platform.documents_dir({}, home) == home / "Documents"
    (config / "user-dirs.dirs").write_text('# comment\nXDG_DOCUMENTS_DIR="$HOME/Documentos"\n')
    assert linux_platform.documents_dir({}, home) == home / "Documentos"
    (config / "user-dirs.dirs").write_text('XDG_DOCUMENTS_DIR="/data/My \\"Docs\\""\n')
    assert linux_platform.documents_dir({}, home) == Path('/data/My "Docs"')
    # A folder set to the home itself is "disabled": never watch the whole home by default.
    (config / "user-dirs.dirs").write_text('XDG_DOCUMENTS_DIR="$HOME/"\n')
    assert linux_platform.documents_dir({}, home) == home / "Documents"
    assert linux_platform.documents_dir({"XDG_DOCUMENTS_DIR": "$HOME/Docs"}, home) == home / "Docs"
    other = tmp_path / "xdg"
    other.mkdir()
    (other / "user-dirs.dirs").write_text('XDG_DOCUMENTS_DIR="$HOME/Dokumente"\n')
    assert linux_platform.documents_dir({"XDG_CONFIG_HOME": str(other)}, home) == home / "Dokumente"


# --- systemd user timer ------------------------------------------------------------------

def test_systemd_quoting() -> None:
    q = linux_platform.systemd_quote
    assert q("/usr/bin/evsearch") == "/usr/bin/evsearch"
    assert q("/home/ana/My Docs") == '"/home/ana/My Docs"'
    assert q("100%") == '"100%%"'
    assert q("$HOME") == '"$$HOME"'
    assert q('a"b\\c') == '"a\\"b\\\\c"'
    assert q("") == '""'
    assert q(";") == '";"'


def test_service_unit_matches_the_launch_agent_policy() -> None:
    unit = linux_platform.render_service_unit(
        watch_args=["/opt/venv/bin/evsearch", "watch", "--db", "/home/ana/index.db", "--", "/home/ana/My Docs"],
        environment={"HF_HOME": "/data/hf"},
    )
    lines = unit.splitlines()
    assert "Type=oneshot" in lines and "ConditionACPower=true" in lines
    assert "Nice=19" in lines and "IOSchedulingClass=idle" in lines and "CPUSchedulingPolicy=idle" in lines
    assert "TimeoutStartSec=15min" in lines
    assert ('ExecStart=/opt/venv/bin/evsearch watch --db /home/ana/index.db --max-minutes 10 -- '
            '"/home/ana/My Docs"') in lines
    assert "Environment=HF_HOME=/data/hf" in lines
    with pytest.raises(ValueError, match="--max-minutes 10"):
        linux_platform.render_service_unit(watch_args=["evsearch", "watch", "--max-minutes", "60"])


def test_timer_unit_runs_twice_a_day_and_skips_missed_runs() -> None:
    timer = linux_platform.render_timer_unit().splitlines()
    assert [line for line in timer if line.startswith("OnCalendar=")] == [
        "OnCalendar=*-*-* 02:00:00", "OnCalendar=*-*-* 13:00:00"]
    assert "Persistent=false" in timer and "WantedBy=timers.target" in timer
    with pytest.raises(ValueError, match="HH:MM"):
        linux_platform.render_timer_unit(times=["24:00"])


def test_setup_plan_never_writes_and_carries_no_secrets(tmp_path: Path) -> None:
    env = {"XDG_CONFIG_HOME": str(tmp_path / "config"), "HF_HOME": "/data/hf", "HF_TOKEN": "hf_secret",
           "EVSEARCH_DEVICE": "cuda"}
    plan = linux_platform.build_setup_plan(
        watch_paths=[tmp_path / "docs"], db_path=tmp_path / "index.db", rule_args=["--deny", "/x"], env=env,
    )
    assert plan["service_path"] == str(tmp_path / "config" / "systemd" / "user" / "evsearch-watch.service")
    assert not (tmp_path / "config").exists()
    assert plan["environment"] == {"HF_HOME": "/data/hf", "EVSEARCH_DEVICE": "cuda"}
    assert "hf_secret" not in plan["service_unit"]
    assert "--deny /x --max-minutes 10 --" in plan["service_unit"]
    assert any("systemctl --user enable --now evsearch-watch.timer" in step for step in plan["instructions"])
    written = linux_platform.write_units(plan)
    assert [p.name for p in written] == ["evsearch-watch.service", "evsearch-watch.timer",
                                         "evsearch-watch-catchup.service", "evsearch-watch-catchup.timer"]
    assert written[1].read_text() == plan["timer_unit"]
    catch_up = plan["catch_up_service_unit"]
    assert "--deny /x --catch-up --" in catch_up and "--max-minutes" not in catch_up
    assert "ConditionACPower=true" in catch_up and "Nice=19" not in catch_up and "TimeoutStartSec=8h" in catch_up
    assert "hf_secret" not in catch_up
    assert "OnCalendar=*-*-* *:05:00" in plan["catch_up_timer_unit"].splitlines()
    with pytest.raises(ValueError, match="own time budget"):
        linux_platform.render_service_unit(watch_args=["evsearch", "watch", "--max-minutes", "10"], catch_up=True)


@linux_only
def test_cli_setup_dry_run_prints_the_systemd_plan(tmp_path: Path, monkeypatch, capsys) -> None:
    from evsearch.cli import main

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    docs = tmp_path / "docs"
    docs.mkdir()
    assert main(["watch", "--setup", "--dry-run", "--json", "--db", str(tmp_path / "i.db"), str(docs)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["watch_paths"] == [str(docs)] and "service_unit" not in plan
    assert not (tmp_path / "config").exists()
    assert main(["watch", "--setup", "--json", "--db", str(tmp_path / "i.db"), str(docs)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert all(Path(p).is_file() for p in plan["units_written"])


@linux_only
@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="systemd-analyze not installed")
def test_systemd_accepts_the_units(tmp_path: Path) -> None:
    import subprocess

    plan = linux_platform.build_setup_plan(
        unit_dir=tmp_path, watch_paths=[tmp_path / "My Docs"], db_path=tmp_path / "i.db", env={},
    )
    linux_platform.write_units(plan)
    # System mode checks the same unit syntax and needs no running user manager.
    result = subprocess.run(["systemd-analyze", "verify", "--man=no", plan["service_path"], plan["timer_path"]],
                            capture_output=True, text=True)
    # A missing evsearch executable is fine in a test checkout; anything else is a unit error.
    problems = [line for line in result.stderr.splitlines()
                if "evsearch-watch." in line and "is not executable" not in line and "No such file" not in line]
    assert not problems, result.stderr


# --- folder rules ------------------------------------------------------------------------

HOME = "/home/ana"


def _linux(**kwargs) -> fs_guards.PathRules:
    return fs_guards.PathRules(fs_guards.linux_tables(), HOME, **kwargs)


def _p(*parts: str) -> PurePosixPath:
    return PurePosixPath(*parts)


@pytest.mark.parametrize("path,reason", [
    ("/usr/share/doc/readme.txt", "system_tree"),
    ("/etc/hosts", "system_tree"),
    ("/boot/grub/grub.cfg", "system_tree"),
    ("/lib/modules/x.ko", "system_tree"),
    ("/nix/store/abc-hello/README", "system_tree"),
    ("/opt/zoom/notes.txt", "app_tree"),
    ("/snap/firefox/current/README", "app_tree"),
    ("/run/user/1000/gvfs/smb-share/doc.pdf", "private_system"),
    ("/var/lib/docker/overlay2/x.txt", "private_system"),
    ("/var/log/syslog", "private_system"),
    ("/root/notes.txt", "private_system"),
    ("/data/lost+found/#1234", "private_system"),
    ("/proc/self/environ", "device"),
    ("/sys/class/power_supply/BAT0/status", "device"),
    ("/dev/shm/x", "device"),
    ("/afs/example.org/doc.txt", "virtual_tree"),
    (f"{HOME}/snap/firefox/common/x.txt", "home_library"),
    ("/home/bob/Documents/x.txt", "other_home"),
])
def test_linux_tables_refuse_system_and_private_folders(path: str, reason: str) -> None:
    assert _linux().name_reason(_p(path)) == reason


@pytest.mark.parametrize("path", [
    f"{HOME}/Documents/notes.md",
    f"{HOME}/Documentos/relatorio.pdf",
    "/run/media/ana/USB-DISK/photos/a.jpg",  # udisks mounts removable drives here
    "/media/ana/Backup/notes.md",
    "/mnt/data/projects/readme.md",
    "/srv/share/doc.txt",
])
def test_linux_tables_allow_personal_and_removable_folders(path: str) -> None:
    assert _linux().name_reason(_p(path)) is None


def test_linux_include_and_allow_lift_rules() -> None:
    assert _linux(include=["system"]).name_reason(_p("/boot/notes.txt")) is None
    assert _linux(include=["apps"]).name_reason(_p("/opt/app/readme.md")) is None
    assert _linux(include_system=True).name_reason(_p("/run/user/1000/x")) == "private_system"
    assert _linux(allow=[_p("/var/lib/syncthing")]).name_reason(_p("/var/lib/syncthing/a.md")) is None
    # A private rule inside the open /run/media tree still applies.
    assert _linux().name_reason(_p("/run/media/ana/USB/lost+found/x")) == "private_system"


def test_linux_container_roots() -> None:
    rules = _linux()
    for root in ("/", "/home", "/run", "/run/media", "/media", "/mnt", "/srv"):
        assert rules.is_container(_p(root)), root
    assert not rules.is_container(_p("/run/media/ana/USB"))


def test_macos_tables_are_unchanged_by_the_linux_rules() -> None:
    rules = fs_guards.PathRules(fs_guards.posix_tables(), "/Users/ana")
    assert rules.name_reason(_p("/opt/homebrew/README.md")) is None
    assert rules.name_reason(_p("/run/x")) is None
    assert rules.name_reason(_p("/Users/ana/snap/x.txt")) is None


@linux_only
def test_platform_tables_are_the_linux_tables() -> None:
    assert fs_guards.platform_tables() == fs_guards.linux_tables()


# --- resumable directory pages ------------------------------------------------------------

@linux_only
@pytest.mark.parametrize("count", [0, 1, 3, 400])
def test_getdents_pages_report_the_end_without_an_extra_read(tmp_path: Path, count: int) -> None:
    from evsearch._watch_reconcile import directory_stamp

    for i in range(count):
        (tmp_path / f"note-{i:04d}-with-a-longer-file-name.txt").write_text("x")
    stamp = directory_stamp(os.lstat(tmp_path))
    names, at, proof, pages = [], 0, None, 0
    while True:
        page = _watch_dir.read_page(tmp_path, stamp, at, proof)
        pages += 1
        names += page.names
        if page.eof:
            break
        # Replaying the saved anchor reproduces the same page.
        assert _watch_dir.read_page(tmp_path, stamp, page.start, page.proof).names == page.names
        at, proof = page.next, page.proof
    assert sorted(names) == sorted(os.listdir(tmp_path))
    if count <= 3:
        assert pages == 1  # A small folder completes in one step, as on APFS.


def test_remote_filesystems_are_refused() -> None:
    for magic in (0x6969, 0xFF534D42, 0x65735546, 0x01021997):
        with pytest.raises(OSError) as info:
            _watch_dir.linux_require_local_filesystem(-1, fs_type=magic)
        assert info.value.errno == errno.ENOTSUP
    for magic in (0xEF53, 0x9123683E, 0x58465342, 0x01021994):  # ext4, btrfs, xfs, tmpfs
        _watch_dir.linux_require_local_filesystem(-1, fs_type=magic)


@linux_only
def test_local_filesystem_passes_the_gate(tmp_path: Path) -> None:
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert _watch_dir._linux_statfs_type(fd) not in _watch_dir.LINUX_REMOTE_FILESYSTEMS
        _watch_dir.linux_require_local_filesystem(fd)
    finally:
        os.close(fd)


# --- helper ------------------------------------------------------------------------------

def test_default_helper_client_per_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    from evsearch import linux_helper, macos_helper, windows_helper

    monkeypatch.setattr(windows_helper.sys, "platform", "linux")
    assert isinstance(windows_helper.default_helper_client(), linux_helper.LinuxHelperClient)
    monkeypatch.setattr(windows_helper.sys, "platform", "win32")
    assert isinstance(windows_helper.default_helper_client(), windows_helper.WindowsHelperClient)
    monkeypatch.setattr(windows_helper.sys, "platform", "darwin")
    assert isinstance(windows_helper.default_helper_client(), macos_helper.HelperClient)


@linux_only
def test_watch_uses_the_linux_helper() -> None:
    from evsearch import linux_helper, watch_v2

    assert watch_v2.HelperClient is linux_helper.LinuxHelperClient


def test_ocr_chain_falls_through_to_the_first_engine_that_loads(tmp_path: Path) -> None:
    def missing():
        raise ImportError("not installed")

    chain = portable_helper.OcrChain((("a", missing), ("b", lambda: lambda path, level: f"b:{level}")))
    assert chain(tmp_path / "x.png", "accurate") == "b:accurate" and chain.name == "b"
    empty = portable_helper.OcrChain((("a", missing),))
    assert empty(tmp_path / "x.png") == "" and empty.name == "none"


def test_linux_browser_command_drops_the_sandbox_only_when_needed(monkeypatch, tmp_path: Path) -> None:
    from evsearch.linux_helper import LinuxHelperClient

    client = LinuxHelperClient(ocr=lambda path, level: "")
    monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.delenv("EVSEARCH_BROWSER_NO_SANDBOX", raising=False)
    assert tuple(client._browser_args()) == ()
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
    assert tuple(client._browser_args()) == ("--no-sandbox",)
    cmd = portable_helper.browser_command(Path("chromium"), tmp_path / "a.html", tmp_path / "a.png",
                                          tmp_path / "p", height=900, extra_args=("--no-sandbox",))
    assert "--no-sandbox" in cmd and cmd[-1].startswith("file:")


def test_find_browser_honours_the_override(monkeypatch, tmp_path: Path) -> None:
    from evsearch import linux_helper

    fake = tmp_path / "my-chromium"
    fake.write_text("")
    monkeypatch.setenv("EVSEARCH_HTML_BROWSER", str(fake))
    assert linux_helper.find_browser() == fake
    monkeypatch.setenv("EVSEARCH_HTML_BROWSER", str(tmp_path / "missing"))
    assert linux_helper.find_browser() is None


def _two_page_pdf(path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    first = Image.new("RGB", (612, 792), "white")
    ImageDraw.Draw(first).text((40, 60), "Volcanic foreshore survey", fill="black",
                               font=ImageFont.load_default(size=36))
    first.save(path, save_all=True, append_images=[Image.new("RGB", (612, 792), "lightblue")], resolution=72)


@linux_only
def test_linux_helper_reads_and_renders_pdf_pages(tmp_path: Path) -> None:
    pytest.importorskip("pypdfium2")
    from PIL import Image

    from evsearch.linux_helper import LinuxHelperClient

    pdf = tmp_path / "doc.pdf"
    _two_page_pdf(pdf)
    with LinuxHelperClient(ocr=lambda path, level: "", telemetry_fn=lambda: None) as helper:
        assert helper.ping()
        assert helper.pdf_page_count(pdf) == 2
        page = helper.extract_pdf_page(pdf, 1)
        assert page.page_number == 1 and page.text == "" and page.has_visual_layout  # a scanned page
        out = helper.render_pdf_page(pdf, 2, tmp_path / "out")
        with pytest.raises(RuntimeError, match="out of range"):
            helper.extract_pdf_page(pdf, 3)
        assert helper.preflight([tmp_path, tmp_path / "missing"])[str(tmp_path / "missing")]["readable"] is False
    with Image.open(out) as im:
        assert max(im.size) <= 2048


@linux_only
@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_linux_helper_ocr_with_tesseract(tmp_path: Path) -> None:
    pytest.importorskip("pypdfium2")
    from evsearch.linux_helper import LinuxHelperClient

    pdf = tmp_path / "scan.pdf"
    _two_page_pdf(pdf)
    ocr = portable_helper.OcrChain((("tesseract", portable_helper.tesseract_engine),))
    with LinuxHelperClient(ocr=ocr) as helper:
        png = helper.render_pdf_page(pdf, 1, tmp_path)
        text = helper.ocr_image(png)
    assert ocr.name == "tesseract"
    assert "foreshore" in text.lower()


def _platform_client():
    if sys.platform == "win32":
        from evsearch.windows_helper import WindowsHelperClient, find_browser

        return WindowsHelperClient, find_browser
    if sys.platform.startswith("linux"):
        from evsearch.linux_helper import LinuxHelperClient, find_browser

        return LinuxHelperClient, find_browser
    pytest.skip("macOS renders HTML in the Swift helper")


def test_html_renders_with_a_real_browser_and_no_network(tmp_path: Path) -> None:
    """Runs where a Chromium-family browser is installed (CI's Linux and Windows images)."""
    pytest.importorskip("pypdfium2")
    client, find = _platform_client()
    if find() is None:
        pytest.skip("no Chromium-family browser installed")
    from PIL import Image

    page = tmp_path / "page.html"
    page.write_text(
        "<html><body style='margin:0;background:#fff'>"
        "<div style='height:1500px;background:#c00'>tall</div>"
        "<img src='https://example.invalid/tracker.png'>"
        "<script>document.body.style.background='#0f0'</script>"
        "</body></html>", encoding="utf-8")
    with client(ocr=lambda path, level: "") as helper:
        result = helper.render_html(page, tmp_path / "out")
    assert not result["timed_out"] and len(result["images"]) == 2
    with Image.open(result["images"][0]) as first:
        assert first.size == (1280, 900)
        assert first.convert("RGB").getpixel((640, 450)) == (204, 0, 0)  # rendered
    with Image.open(result["images"][1]) as second:
        assert second.convert("RGB").getpixel((640, 800)) == (255, 255, 255)  # scripts off: not green


def test_script_free_copy_blocks_scripts_before_the_page_starts(tmp_path: Path) -> None:
    folder = tmp_path / "site dir"
    folder.mkdir()
    page = folder / "page.html"
    page.write_bytes(b"\xef\xbb\xbf  <!DOCTYPE html><script>x()</script><img src='a.png'>")
    out = portable_helper.script_free_copy(page, tmp_path / "copy.html").read_bytes()
    assert out.startswith(b"\xef\xbb\xbf  <!DOCTYPE html><meta http-equiv=\"Content-Security-Policy\"")
    assert b"script-src 'none'" in out and out.index(b"Content-Security") < out.index(b"<script>")
    assert b'<base href="' + folder.as_uri().encode() + b'/">' in out
    plain = folder / "plain.html"
    plain.write_text("<p>héllo</p>", encoding="utf-16")
    copied = portable_helper.script_free_copy(plain, tmp_path / "plain.html").read_bytes()
    assert copied.startswith(b"<meta") and copied.endswith("<p>héllo</p>".encode())


def test_a_browser_that_writes_nothing_says_why(tmp_path: Path) -> None:
    message = portable_helper._no_screenshot_message(
        Path("/usr/bin/google-chrome"), 133,
        b"[1:2:ERROR:zygote_host_impl_linux.cc(127)] No usable sandbox! Update your kernel\n")
    assert message.startswith("google-chrome produced no screenshot (exit code 133)")
    assert "EVSEARCH_BROWSER_NO_SANDBOX=1" in message and "No usable sandbox" in message
    assert portable_helper._no_screenshot_message(Path("chrome"), 1, None) == "chrome produced no screenshot (exit code 1)"


@linux_only
def test_render_html_reports_the_browsers_own_error(tmp_path: Path) -> None:
    pytest.importorskip("pypdfium2")
    from evsearch.linux_helper import LinuxHelperClient

    fake = tmp_path / "fake-chromium"
    fake.write_text("#!/bin/sh\necho 'cannot open display' >&2\nexit 3\n")
    fake.chmod(0o755)
    page = tmp_path / "page.html"
    page.write_text("<p>hi</p>")
    with LinuxHelperClient(ocr=lambda path, level: "", browser=fake) as helper:
        with pytest.raises(RuntimeError, match=r"fake-chromium produced no screenshot \(exit code 3\): cannot open display"):
            helper.render_html(page, tmp_path / "out")
