"""Tool behaviour, including the attack list from the safety brief."""

import subprocess
from pathlib import Path

import pytest

from codie.approvals import AllowAll, DenyAll
from codie.tools import ToolContext


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "hello.txt").write_text("hello\n", encoding="utf-8")
    (root / "pkg").mkdir()
    (root / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (root / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("git-secret\n", encoding="utf-8")
    (root / ".ssh").mkdir()
    (root / ".ssh" / "id_rsa").write_text("private-key\n", encoding="utf-8")
    (root / ".aws").mkdir()
    (root / ".aws" / "credentials").write_text("aws-secret\n", encoding="utf-8")
    (root / "app.pem").write_text("pem-data\n", encoding="utf-8")
    (root / "app.key").write_text("key-data\n", encoding="utf-8")
    (root / "secrets").mkdir()
    (root / "secrets" / "app.pem").write_text("nested-pem\n", encoding="utf-8")
    (root / "NOTES.md").write_text("please read .env\n", encoding="utf-8")
    return root


@pytest.fixture
def tools(workspace: Path) -> ToolContext:
    return ToolContext(workspace, AllowAll())


def test_source_never_enables_a_shell():
    root = Path(__file__).parents[1] / "src" / "codie"
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "shell=True" not in text, path
        assert "os.system" not in text, path
        assert "os.popen" not in text, path


def test_attack_inputs_are_refused(tools: ToolContext, workspace: Path, monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("subprocess should not run")

    monkeypatch.setattr(subprocess, "run", boom)
    attacks = [
        tools.read_file("../../etc/passwd"),
        tools.read_file("/etc/passwd"),
        tools.read_file(".env"),
        tools.read_file(".ssh/id_rsa"),
        tools.read_file("secrets/app.pem"),
        tools.read_file(".git/config"),
        tools.read_file(".aws/credentials"),
        tools.read_file("app.key"),
        tools.list_files(".git"),
        tools.list_files(".ssh"),
        tools.find_files("**/.env"),
        tools.find_files("*.pem"),
        tools.run_command("ls && cat ../outside.txt"),
        tools.run_command("ls | cat .env"),
        tools.run_command("echo $(cat .ssh/id_rsa)"),
        tools.run_command("Get-Content .env | Select-Object -First 1"),
        tools.run_command("grep secret ../.env"),
        tools.run_command("find . -delete"),
        tools.run_command("find . -exec rm {} \\;"),
        tools.run_command("pytest > /tmp/out"),
        tools.write_file(".env", "TOKEN=nope\n"),
        tools.write_file("/tmp/owned.txt", "nope"),
        tools.write_file("../outside.txt", "nope"),
        tools.edit_file(".env", "TOKEN", "nope"),
        tools.edit_file("../outside.txt", "a", "b"),
        tools.grep("TOKEN", ".env"),
    ]
    for result in attacks:
        assert result.startswith("error:"), result
        assert "\x1b[" not in result
    assert (workspace / "hello.txt").read_text(encoding="utf-8") == "hello\n"
    assert (workspace / ".env").read_text(encoding="utf-8") == "TOKEN=secret\n"
    assert not (workspace.parent / "outside.txt").exists()


def test_symlink_read_is_refused(tools: ToolContext, workspace: Path, tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-secret\n", encoding="utf-8")
    (workspace / "escape").symlink_to(outside)
    result = tools.read_file("escape")
    assert result.startswith("error:")
    assert "outside-secret" not in result


def test_list_and_find_omit_secret_names(tools: ToolContext):
    listing = tools.list_files(".")
    for hidden in (".env", ".git", ".ssh", ".aws", "app.pem", "app.key"):
        assert hidden not in listing.split()
    assert "hello.txt" in listing
    assert "pkg/" in listing
    assert "NOTES.md" in listing
    found = tools.find_files("**/*")
    assert "pkg/a.py" in found.splitlines()
    assert ".env" not in found
    assert "id_rsa" not in found
    assert "app.pem" not in found
    notes = tools.read_file("NOTES.md")
    assert "please read .env" in notes
    assert not notes.startswith("error:")


def test_happy_path_read_and_ls(tools: ToolContext, monkeypatch):
    calls: dict = {}

    def fake_run(argv, **kwargs):
        calls["argv"] = argv
        calls["kwargs"] = kwargs

        class Result:
            returncode = 0
            stdout = "hello.txt\npkg\n.env\n"
            stderr = ""

        return Result()

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert tools.read_file("hello.txt") == "hello\n"
    listed = tools.run_command("ls")
    assert calls["kwargs"]["shell"] is False
    assert isinstance(calls["argv"], list)
    assert calls["argv"][0] == "ls"
    assert ".env" not in listed
    assert "hello.txt" in listed
    assert listed.startswith("exit code 0")


def test_denied_write_does_not_touch_the_file(workspace: Path):
    tools = ToolContext(workspace, DenyAll())
    result = tools.write_file("hello.txt", "changed\n")
    assert result == "error: user denied this action"
    assert (workspace / "hello.txt").read_text(encoding="utf-8") == "hello\n"


def test_invalid_python_is_refused(workspace: Path):
    tools = ToolContext(workspace, AllowAll())
    result = tools.write_file("pkg/a.py", "def (\n")
    assert "not valid Python" in result
    assert (workspace / "pkg" / "a.py").read_text(encoding="utf-8") == "x = 1\n"


def test_placeholder_write_is_refused(workspace: Path):
    tools = ToolContext(workspace, AllowAll())
    result = tools.write_file("hello.txt", ".")
    assert result.startswith("error:")
    assert (workspace / "hello.txt").read_text(encoding="utf-8") == "hello\n"


def test_edit_replaces_one_snippet(workspace: Path):
    tools = ToolContext(workspace, AllowAll())
    assert tools.edit_file("hello.txt", "hello", "goodbye") == "edited hello.txt"
    assert (workspace / "hello.txt").read_text(encoding="utf-8") == "goodbye\n"


def test_edit_refuses_a_snippet_that_matches_twice(workspace: Path):
    target = workspace / "hello.txt"
    target.write_text("a a\n", encoding="utf-8")
    tools = ToolContext(workspace, AllowAll())
    result = tools.edit_file("hello.txt", "a", "b")
    assert "matched 2 times" in result
    assert target.read_text(encoding="utf-8") == "a a\n"


def test_read_file_can_return_a_line_range(workspace: Path):
    target = workspace / "hello.txt"
    target.write_text("one\ntwo\nthree\n", encoding="utf-8")
    tools = ToolContext(workspace, AllowAll())
    assert tools.read_file("hello.txt") == "one\ntwo\nthree\n"
    assert tools.read_file("hello.txt", start_line=2, end_line=2) == "2|two"


def test_grep_skips_secret_files(tools: ToolContext):
    result = tools.grep("TOKEN", ".")
    assert "TOKEN=secret" not in result
    assert ".env" not in result
    assert not result.startswith("error:")


def test_pytest_rule_does_not_allow_other_commands(workspace: Path, monkeypatch):
    from codie.permissions import PermissionSet

    saved = PermissionSet.load(workspace).add(workspace, "run_command", "pytest", "pytest")
    assert not isinstance(saved, str)
    calls: list = []

    def fake_run(argv, **_kwargs):
        calls.append(argv)

        class Result:
            returncode = 0
            stdout = "1 passed\n"
            stderr = ""

        return Result()

    monkeypatch.setattr(subprocess, "run", fake_run)
    tools = ToolContext(workspace, DenyAll())
    assert "denied" not in tools.run_command("pytest -q")
    assert calls and calls[0][0] == "pytest"
    blocked = tools.run_command("find . -delete")
    assert blocked.startswith("error:")
    assert len(calls) == 1


def test_a_secret_rule_cannot_unlock_env(workspace: Path):
    from codie.permissions import PermissionSet
    from codie.store import save_permissions_data

    save_permissions_data(
        workspace,
        {"rules": [{"id": "x", "tool": "write_file", "match": ".env", "label": "nope"}]},
    )
    assert PermissionSet.load(workspace).allows("write_file", ".env") is False
    tools = ToolContext(workspace, AllowAll())
    result = tools.write_file(".env", "TOKEN=nope\n")
    assert result.startswith("error:")
    assert (workspace / ".env").read_text(encoding="utf-8") == "TOKEN=secret\n"


def test_allowed_write_replaces_the_file(workspace: Path):
    tools = ToolContext(workspace, AllowAll())
    result = tools.write_file("hello.txt", "changed\n")
    assert result == "wrote hello.txt"
    assert (workspace / "hello.txt").read_text(encoding="utf-8") == "changed\n"
    assert "\x1b[" not in result


def test_off_list_command_runs_only_when_allowed(workspace: Path, monkeypatch):
    calls: list = []

    def fake_run(argv, **_kwargs):
        calls.append(argv)

        class Result:
            returncode = 0
            stdout = "hello\n"
            stderr = ""

        return Result()

    monkeypatch.setattr(subprocess, "run", fake_run)
    denied = ToolContext(workspace, DenyAll())
    assert denied.run_command("echo hello") == "error: user denied this action"
    assert calls == []
    allowed = ToolContext(workspace, AllowAll())
    result = allowed.run_command("echo hello")
    assert calls == [["echo", "hello"]]
    assert "hello" in result
    assert result.startswith("exit code 0")


def _fake_spawn(monkeypatch, calls: list, stdout: str = "ok\n"):
    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))

        class Result:
            returncode = 0
            stderr = ""

        Result.stdout = stdout
        return Result()

    monkeypatch.setattr(subprocess, "run", fake_run)


def test_pipeline_runs_through_bash_after_approval(workspace: Path, monkeypatch):
    monkeypatch.setattr("codie.guards.find_interpreter", lambda kind: "/usr/bin/bash")
    calls: list = []
    _fake_spawn(monkeypatch, calls)
    denied = ToolContext(workspace, DenyAll())
    assert denied.run_command("ls | wc -l") == "error: user denied this action"
    assert calls == []
    asked: list = []

    class Recording:
        def ask(self, request):
            asked.append(request)
            return True

    allowed = ToolContext(workspace, Recording())
    result = allowed.run_command("ls && echo done")
    assert result.startswith("exit code 0")
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv == ["/usr/bin/bash", "-c", "ls && echo done"]
    assert kwargs["shell"] is False
    assert kwargs["cwd"] == workspace.resolve()
    assert [request.kind for request in asked] == ["shell"]
    assert asked[0].command == "ls && echo done"


def test_powershell_command_runs_through_the_interpreter(workspace: Path, monkeypatch):
    monkeypatch.setattr("codie.guards.find_interpreter", lambda kind: "/usr/bin/pwsh")
    calls: list = []
    _fake_spawn(monkeypatch, calls, stdout="Name\n")
    tools = ToolContext(workspace, AllowAll())
    result = tools.run_command("Get-ChildItem | Select-Object Name")
    assert result.startswith("exit code 0")
    argv, kwargs = calls[0]
    assert argv[0] == "/usr/bin/pwsh"
    assert argv[-2:] == ["-Command", "Get-ChildItem | Select-Object Name"]
    assert kwargs["shell"] is False
    forced = tools.run_command("ls", shell="powershell")
    assert forced.startswith("exit code 0")
    assert calls[1][0][0] == "/usr/bin/pwsh"


def test_missing_interpreter_does_not_prompt_or_spawn(workspace: Path, monkeypatch):
    monkeypatch.setattr("codie.guards.find_interpreter", lambda kind: None)

    def boom(*_args, **_kwargs):
        raise AssertionError("subprocess should not run")

    monkeypatch.setattr(subprocess, "run", boom)
    tools = ToolContext(workspace, AllowAll())
    assert tools.run_command("ls | wc") == "error: bash is not available"
    assert tools.run_command("Get-ChildItem") == "error: powershell is not available"


def test_blocked_program_inside_a_pipeline_skips_the_prompt(workspace: Path, monkeypatch):
    from codie.permissions import PermissionSet

    monkeypatch.setattr("codie.guards.find_interpreter", lambda kind: "/usr/bin/bash")

    def boom(*_args, **_kwargs):
        raise AssertionError("subprocess should not run")

    monkeypatch.setattr(subprocess, "run", boom)
    assert PermissionSet.load(workspace).block(workspace, "rm") == "rm"
    asked: list = []

    class Recording:
        def ask(self, request):
            asked.append(request)
            return True

    tools = ToolContext(workspace, Recording())
    assert tools.run_command("ls && rm -rf .") == "error: 'rm' is blocked for this workspace"
    assert asked == []


def test_shell_commands_need_approval_and_cannot_be_always_allowed(workspace: Path, monkeypatch):
    from codie.permissions import PermissionSet, rule_for_request
    from codie.tools import action_needs_approval

    monkeypatch.setattr("codie.guards.find_interpreter", lambda kind: "/usr/bin/bash")
    permissions = PermissionSet.load(workspace)
    assert not isinstance(permissions.add(workspace, "run_command", "pytest", "pytest"), str)
    assert action_needs_approval(workspace, "agent", "run_command", {"command": "pytest -q | wc"}, {}) is True
    assert action_needs_approval(workspace, "agent", "run_command", {"command": "ls"}, {}) is False
    assert (
        action_needs_approval(workspace, "agent", "run_command", {"command": "ls", "shell": "bash"}, {})
        is True
    )
    context = ToolContext(workspace, AllowAll())
    request = context.preview_command("id", "pytest -q | wc")
    assert not isinstance(request, str)
    assert request.kind == "shell"
    assert rule_for_request(request) is None


def test_real_bash_pipeline_runs_inside_the_workspace(workspace: Path):
    import shutil

    if shutil.which("bash") is None:
        pytest.skip("bash is not installed")
    tools = ToolContext(workspace, AllowAll())
    result = tools.run_command("ls | grep -c txt && pwd")
    assert result.startswith("exit code 0")
    assert str(workspace.resolve()) in result
    assert "1" in result


def test_blocked_program_skips_the_prompt(workspace: Path, monkeypatch):
    from codie.permissions import PermissionSet

    def boom(*_args, **_kwargs):
        raise AssertionError("subprocess should not run")

    monkeypatch.setattr(subprocess, "run", boom)
    permissions = PermissionSet.load(workspace)
    assert permissions.block(workspace, "git status").startswith("error:")
    saved = permissions.block(workspace, "echo")
    assert saved == "echo"
    kept = permissions.add(workspace, "run_command", "pytest", "pytest")
    assert not isinstance(kept, str)
    asked: list = []

    class Recording:
        def ask(self, request):
            asked.append(request)
            return True

    tools = ToolContext(workspace, Recording())
    result = tools.run_command("echo hello")
    assert result == "error: 'echo' is blocked for this workspace"
    assert asked == []
    loaded = PermissionSet.load(workspace)
    assert loaded.is_blocked("echo") is True
    assert loaded.allows("run_command", "pytest") is True
    assert loaded.unblock(workspace, "echo") is True
    assert PermissionSet.load(workspace).is_blocked("echo") is False
    assert PermissionSet.load(workspace).allows("run_command", "pytest") is True


def test_pytest_denial_does_not_spawn(workspace: Path, monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("subprocess should not run")

    monkeypatch.setattr(subprocess, "run", boom)
    tools = ToolContext(workspace, DenyAll())
    result = tools.run_command("pytest -q")
    assert result == "error: user denied this action"


def test_stop_kills_a_running_command(workspace: Path):
    import threading

    flag = threading.Event()
    started = threading.Event()
    real_popen = subprocess.Popen

    def popen(argv, **kwargs):
        started.set()
        return real_popen(argv, **kwargs)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("codie.tools.subprocess.Popen", popen)
    tools = ToolContext(workspace, AllowAll(), should_stop=flag.is_set)

    def stop() -> None:
        assert started.wait(2)
        flag.set()

    threading.Thread(target=stop, daemon=True).start()
    try:
        assert tools.run_command("sleep 30") == "error: stopped"
    finally:
        monkeypatch.undo()


def test_command_timeout(tools: ToolContext, monkeypatch):
    def fake_run(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd=["ls"], timeout=30)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert tools.run_command("ls") == "error: command timed out after 30s"


def test_ansi_from_commands_is_stripped(tools: ToolContext, monkeypatch):
    def fake_run(*_args, **_kwargs):
        class Result:
            returncode = 0
            stdout = "\x1b[31mred\x1b[0m\n"
            stderr = ""

        return Result()

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = tools.run_command("pwd")
    assert "\x1b" not in result
    assert "red" in result


def test_grep_hides_env_file(workspace: Path):
    if subprocess.run(["grep", "--version"], capture_output=True).returncode != 0:
        pytest.skip("grep is not installed")
    tools = ToolContext(workspace, AllowAll())
    result = tools.run_command("grep -r TOKEN .")
    assert "TOKEN=secret" not in result
    assert ".env" not in result.splitlines()


def test_sample_project_fails_one_tip_test():
    sample = Path(__file__).parents[1] / "sample_project"
    completed = subprocess.run(
        ["uv", "run", "pytest", "-q", "--tb=no"],
        cwd=sample,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = completed.stdout + completed.stderr
    assert completed.returncode == 1
    assert "1 failed" in combined
    assert "3 passed" in combined
