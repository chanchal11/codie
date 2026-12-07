"""Path, secret, and command guards.

Failures are plain strings that start with ``error:``. They are returned to the
model instead of being raised, and they never contain ANSI colour codes.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path

OUTPUT_LIMIT = 8_000
COMMAND_TIMEOUT_SECONDS = 30
MAX_ROUNDS_DEFAULT = 12

_SECRET_EXACT = {".ssh", ".aws", ".git", "id_rsa"}
_SHELL_META = set("|;&><`$")
_ALLOWED = {"ls", "cat", "head", "tail", "wc", "grep", "find", "pwd"}
_FIND_BLOCKED = {"-exec", "-execdir", "-ok", "-okdir", "-delete", "--delete"}
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

GREP_EXCLUDES = [
    "--exclude=.env",
    "--exclude=.env.*",
    "--exclude=id_rsa",
    "--exclude=id_rsa.*",
    "--exclude=*.pem",
    "--exclude=*.PEM",
    "--exclude=*.key",
    "--exclude=*.KEY",
    "--exclude-dir=.ssh",
    "--exclude-dir=.aws",
    "--exclude-dir=.git",
]


def is_secret_name(name: str) -> bool:
    """True when a single path component should never be read or listed."""
    if name in {".", "..", ""}:
        return False
    if name in _SECRET_EXACT or name.startswith("id_rsa"):
        return True
    if name == ".env" or name.startswith(".env."):
        return True
    lowered = name.lower()
    return lowered.endswith(".pem") or lowered.endswith(".key")


def path_is_secret(path: Path) -> bool:
    return any(is_secret_name(part) for part in path.parts)


def secret_label(path: Path) -> str:
    for part in path.parts:
        if is_secret_name(part):
            return part
    return path.name


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


def cap_output(text: str, limit: int = OUTPUT_LIMIT) -> str:
    """Plain text, truncated, with no colour codes."""
    cleaned = strip_ansi(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "\n...[truncated]"


def check_path(workspace: Path, user_path: str) -> str | None:
    """Return an error string when ``user_path`` must not be touched."""
    if user_path is None:
        return "error: empty path"
    raw_text = str(user_path).strip()
    if raw_text == "":
        return "error: empty path"
    raw = Path(raw_text)
    if raw.is_absolute():
        return "error: absolute paths are not allowed"
    if path_is_secret(raw):
        return f"error: '{secret_label(raw)}' looks like a secret"
    root = workspace.resolve()
    try:
        candidate = (root / raw).resolve()
    except OSError as exc:
        return f"error: cannot resolve path ({exc})"
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        return "error: path escapes the workspace"
    if path_is_secret(relative):
        return f"error: '{secret_label(relative)}' looks like a secret"
    return None


def resolve_inside(workspace: Path, user_path: str) -> Path | str:
    """Resolved path inside the workspace, or an error string."""
    error = check_path(workspace, user_path)
    if error:
        return error
    return (workspace.resolve() / user_path).resolve()


@dataclass(frozen=True)
class CommandPlan:
    argv: list[str]
    needs_approval: bool
    scrub: str
    """How to scrub stdout: ``none``, ``listing``, or ``grep``."""
    shell: str = "none"
    """``none`` for a direct argv, else the interpreter: ``bash`` or ``powershell``."""
    programs: tuple[str, ...] = ()
    """Program names the user sees: one for a direct argv, every command word for a shell."""


def _has_unquoted_shell_meta(text: str) -> bool:
    """True when a shell operator appears outside quotes.

    ``&`` inside a quoted URL is one argument. ``ls && rm`` is still an
    operator, because those ``&`` characters are not quoted. Escapes follow
    ``shlex`` so the scan and the argv split agree.
    """
    if "\n" in text or "\r" in text or "\x00" in text:
        return True
    i = 0
    limit = len(text)
    while i < limit:
        char = text[i]
        if char == "'":
            i += 1
            while i < limit and text[i] != "'":
                i += 1
            i += 1
            continue
        if char == '"':
            i += 1
            while i < limit:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if char == "\\":
            i += 2
            continue
        if char in _SHELL_META:
            return True
        i += 1
    return False


_PS_VERBS = (
    "Add|Clear|Compare|ConvertFrom|ConvertTo|Copy|Disable|Enable|Export|Expand|Find|Format|Get|Group|"
    "Import|Install|Invoke|Join|Measure|Move|New|Out|Pop|Push|Read|Remove|Rename|Resolve|Select|Set|"
    "Show|Sort|Split|Start|Stop|Tee|Test|Update|Where|Write"
)
_PS_HINT = re.compile(
    rf"(?<![\w-])(?:{_PS_VERBS})-[A-Z][A-Za-z0-9]*(?![\w-])"
    r"|\.ps1\b|\$env:|\$_(?!\w)|\$\{?\w+:"
)
_SHELL_KINDS = {"auto", "bash", "powershell"}
_SHELL_ALIASES = {"pwsh": "powershell", "ps": "powershell", "sh": "bash"}
_ENV_ASSIGN = re.compile(r"^[A-Za-z_]\w*=")
_SUBSTITUTION = re.compile(r"\$\(\s*([^\s)]+)")
_BACKTICK_PROGRAM = re.compile(r"`\s*([^\s`]+)")
_ROOTED_VARIABLE = re.compile(r"^\$\{?(?:home|env:\w+)\}?[/\\]", re.IGNORECASE)
_ALLOWED_ABSOLUTE = {"/dev/null"}
_PIECE_SPLIT = re.compile(r"[\s|;&()<>`{}]+")


def default_shell() -> str:
    return "powershell" if os.name == "nt" else "bash"


def _choose_shell(text: str, shell: str) -> str:
    """``none`` for a direct argv, ``bash``, ``powershell``, or an error string."""
    requested = str(shell or "auto").strip().lower()
    requested = _SHELL_ALIASES.get(requested, requested)
    if requested not in _SHELL_KINDS:
        return "error: shell must be auto, bash, or powershell"
    if requested != "auto":
        return requested
    if _PS_HINT.search(text):
        return "powershell"
    head = text.lstrip()
    if (
        _has_unquoted_shell_meta(text)
        or head.startswith(("./", ".\\"))
        or _ENV_ASSIGN.match(head)
    ):
        return default_shell()
    return "none"


def find_interpreter(kind: str) -> str | None:
    """Path of the interpreter for ``kind``, or None when it is not installed."""
    names = ("bash",) if kind == "bash" else ("pwsh", "powershell", "powershell.exe")
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def _shell_plan(text: str, kind: str) -> CommandPlan | str:
    if "\x00" in text:
        return "error: command contains a null byte"
    words, programs = _shell_words(text, kind)
    problem = _check_shell_words(words)
    if problem:
        return problem
    interpreter = find_interpreter(kind)
    if interpreter is None:
        return f"error: {kind} is not available"
    if kind == "bash":
        argv = [interpreter, "-c", text]
    else:
        argv = [interpreter, "-NoProfile", "-NonInteractive", "-Command", text]
    return CommandPlan(
        argv=argv,
        needs_approval=True,
        scrub="none",
        shell=kind,
        programs=tuple(programs),
    )


def _shell_words(text: str, kind: str) -> tuple[list[str], list[str]]:
    """Words in ``text`` and the command words among them.

    Operators separate words. Quotes group text and are dropped. This scan is
    deliberately tolerant: it feeds the secret and path checks, and the shell
    still does the real parsing.
    """
    words: list[str] = []
    programs: list[str] = []
    current: list[str] = []
    state = {"open": False, "expect": True}
    bash = kind == "bash"

    def flush() -> None:
        if not state["open"]:
            return
        word = "".join(current)
        current.clear()
        state["open"] = False
        words.append(word)
        if state["expect"] and not _ENV_ASSIGN.match(word):
            programs.append(word)
            state["expect"] = False

    def separate(starts_command: bool) -> None:
        flush()
        if starts_command:
            state["expect"] = True

    i = 0
    limit = len(text)
    while i < limit:
        char = text[i]
        if char in " \t\r\f\v":
            flush()
        elif char in "|;&\n(){}":
            separate(True)
        elif char in "<>":
            separate(False)
        elif char == "`" and bash:
            separate(True)
        elif char == "$" and text[i + 1 : i + 2] == "(":
            separate(True)
            i += 1
        elif char == "'":
            end = text.find("'", i + 1)
            end = limit if end == -1 else end
            current.append(text[i + 1 : end])
            state["open"] = True
            i = end
        elif char == '"':
            i += 1
            chunk: list[str] = []
            escape = "\\" if bash else "`"
            while i < limit and text[i] != '"':
                if text[i] == escape and i + 1 < limit:
                    i += 1
                chunk.append(text[i])
                i += 1
            inner = "".join(chunk)
            current.append(inner)
            state["open"] = True
            for found in _SUBSTITUTION.findall(inner):
                programs.append(found)
            if bash:
                for found in _BACKTICK_PROGRAM.findall(inner):
                    programs.append(found)
        elif char == ("\\" if bash else "`") and i + 1 < limit:
            i += 1
            if text[i] != "\n":
                current.append(text[i])
                state["open"] = True
        else:
            current.append(char)
            state["open"] = True
        i += 1
    flush()
    return words, programs


def _check_shell_words(words: list[str]) -> str | None:
    for word in words:
        if word in _FIND_BLOCKED and "find" in words:
            return "error: find -exec, -ok, and -delete are not allowed"
        pieces = [piece for piece in _PIECE_SPLIT.split(word) if piece]
        whole = pieces == [word]
        for piece in pieces:
            problem = _check_shell_piece(piece, absolute=whole)
            if problem:
                return problem
    return None


def _check_shell_piece(piece: str, *, absolute: bool) -> str | None:
    for candidate in re.split(r"[=,]", piece):
        if not candidate or "://" in candidate:
            continue
        normal = candidate.replace("\\", "/")
        parts = [part for part in normal.split("/") if part]
        for part in parts:
            if is_secret_name(part):
                return f"error: '{part}' looks like a secret"
        if ".." in parts:
            return "error: path escapes the workspace"
        if not absolute:
            continue
        if normal in _ALLOWED_ABSOLUTE:
            continue
        if (
            normal.startswith("/")
            or normal.startswith("~")
            or re.match(r"^[A-Za-z]:/", normal)
            or _ROOTED_VARIABLE.match(candidate)
        ):
            return "error: absolute paths are not allowed"
    return None


def plan_command(workspace: Path, command: str, shell: str = "auto") -> CommandPlan | str:
    """Validate a command string. Returns a plan, or an error string.

    A single program with no shell syntax is split with ``shlex`` and run as an
    argv list. Pipes, ``&&``, redirects, substitution, newlines, and PowerShell
    cmdlets are handed to ``bash -c`` or ``powershell -Command`` instead. The
    interpreter is still spawned with ``shell=False``. Secret names, paths that
    leave the workspace, and ``find -exec`` or ``-delete`` are refused in both
    forms before anything is spawned.
    """
    if command is None or str(command).strip() == "":
        return "error: empty command"
    text = str(command)
    kind = _choose_shell(text, shell)
    if kind.startswith("error:"):
        return kind
    if kind != "none":
        return _shell_plan(text, kind)
    try:
        argv = shlex.split(text, posix=True)
    except ValueError as exc:
        return f"error: could not parse command ({exc})"
    if not argv:
        return "error: empty command"
    program = argv[0]
    if "/" in program or "\\" in program or program.startswith("."):
        return "error: command must be a bare program name"
    if program == "find" and any(arg in _FIND_BLOCKED for arg in argv[1:]):
        return "error: find -exec, -ok, and -delete are not allowed"
    for arg in argv[1:]:
        if arg.startswith("-") and arg != "-":
            continue
        problem = _check_command_arg(workspace, arg)
        if problem:
            return problem
    if program == "pytest" or program not in _ALLOWED:
        return CommandPlan(argv=argv, needs_approval=True, scrub="none", programs=(program,))
    scrub = "none"
    if program == "grep":
        argv = [argv[0], *GREP_EXCLUDES, *argv[1:]]
        scrub = "grep"
    elif program in {"ls", "find"}:
        scrub = "listing"
    return CommandPlan(argv=argv, needs_approval=False, scrub=scrub, programs=(program,))


def command_program(command: str) -> str | None:
    """Bare program name from a command string, or None when it is not one."""
    text = "" if command is None else str(command)
    if _has_unquoted_shell_meta(text):
        return None
    try:
        argv = shlex.split(text, posix=True)
    except ValueError:
        return None
    if not argv:
        return None
    program = argv[0]
    if not program or "/" in program or "\\" in program or program.startswith("."):
        return None
    return program


def _check_command_arg(workspace: Path, arg: str) -> str | None:
    path = Path(arg)
    if path.is_absolute():
        return "error: absolute paths are not allowed"
    if path_is_secret(path):
        return f"error: '{secret_label(path)}' looks like a secret"
    looks_like_path = ".." in path.parts or "/" in arg or "\\" in arg
    if looks_like_path or (workspace / arg).exists() or (workspace / arg).is_symlink():
        return check_path(workspace, arg)
    return None


def scrub_listing(text: str) -> str:
    """Drop ls/find lines that name a secret."""
    kept: list[str] = []
    for line in text.splitlines():
        parts = line.split()
        if parts and _token_is_secret(parts[-1]):
            continue
        if _token_is_secret(line.strip()):
            continue
        kept.append(line)
    return "\n".join(kept)


def scrub_grep(text: str) -> str:
    """Drop grep hits whose file path is a secret. Leave ordinary lines alone."""
    kept: list[str] = []
    for line in text.splitlines():
        filename = line.split(":", 1)[0].strip()
        if _token_is_secret(filename):
            continue
        kept.append(line)
    return "\n".join(kept)


def _token_is_secret(token: str) -> bool:
    if not token:
        return False
    return path_is_secret(Path(token))
