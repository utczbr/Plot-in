from __future__ import annotations

from pathlib import Path
import re

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BATCH_FILES = ["install_windows.bat", "run_windows.bat"]


def _strip_quoted_and_escaped(text: str) -> str:
    """Remove quoted segments and caret-escaped chars to inspect cmd.exe block structure."""
    out = []
    in_quotes = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "^" and not in_quotes and i + 1 < len(text):
            i += 2
            continue
        if ch == '"':
            in_quotes = not in_quotes
        elif not in_quotes:
            out.append(ch)
        i += 1
    return "".join(out)


@pytest.mark.parametrize("filename", BATCH_FILES)
def test_windows_batch_files_are_crlf_and_pure_ascii(filename: str):
    raw = (REPO_ROOT / filename).read_bytes()
    assert b"\r\n" in raw
    # Every LF must be preceded by CR (no bare LF).
    assert raw.count(b"\r\n") == raw.count(b"\n"), f"{filename} contains bare LF line endings"
    # Pure ASCII ensures cmd.exe never misparses UTF-8 bytes after chcp switches.
    non_ascii = [b for b in raw if b >= 128]
    assert not non_ascii, f"{filename} contains non-ASCII bytes"


@pytest.mark.parametrize("filename", BATCH_FILES)
def test_windows_batch_files_have_no_paren_block_hazards(filename: str):
    lines = (REPO_ROOT / filename).read_text(encoding="ascii").splitlines()
    depth = 0
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if depth > 0:
            assert not stripped.startswith("::"), (
                f"{filename}:{idx} uses '::' comment inside parenthesized block"
            )
            if re.match(r"^(echo|ECHO)\b", stripped):
                # Outside quotes/caret-escapes, echo lines inside (...) must not contain ')'.
                unquoted = _strip_quoted_and_escaped(stripped)
                assert ")" not in unquoted, (
                    f"{filename}:{idx} has unescaped ')' in echo inside block: {line}"
                )

        # Track parenthesized block depth using cmd.exe unquoted tokens outside rem lines.
        if re.match(r"^(rem|REM)\b", stripped) or stripped.startswith("::"):
            continue
        unquoted = _strip_quoted_and_escaped(stripped)
        for ch in unquoted:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                assert depth >= 0, f"{filename}:{idx} has unmatched ')'"

    assert depth == 0, f"{filename} has unclosed '(' block (depth={depth})"


def test_run_windows_bat_enables_faulthandler_and_initializes_vcrt():
    text = (REPO_ROOT / "run_windows.bat").read_text(encoding="ascii")
    assert 'set "PYTHONFAULTHANDLER=1"' in text
    assert 'set "VCRT_VER="' in text


def test_install_windows_bat_quotes_cd_directory():
    text = (REPO_ROOT / "install_windows.bat").read_text(encoding="ascii")
    assert 'cd /d %~dp0' not in text
    assert ('cd /d "%~dp0"' in text) or ('cd /d "%SCRIPT_DIR%"' in text)
