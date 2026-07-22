"""Tests for the lazy .env loader in liquid_org.composition.llm."""

from __future__ import annotations

from pathlib import Path

from liquid_org.composition.llm import load_dotenv


def test_load_dotenv_missing_file_is_noop(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    n = load_dotenv(tmp_path / "does_not_exist.env")
    assert n == 0
    assert "ANTHROPIC_AUTH_TOKEN" not in __import__("os").environ


def test_load_dotenv_populates_env_vars(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("FOO_BAR", raising=False)
    path = tmp_path / ".env"
    path.write_text("ANTHROPIC_AUTH_TOKEN=sk-ant-oat-fake\nFOO_BAR=baz\n")
    n = load_dotenv(path)
    assert n == 2
    import os

    assert os.environ["ANTHROPIC_AUTH_TOKEN"] == "sk-ant-oat-fake"
    assert os.environ["FOO_BAR"] == "baz"


def test_load_dotenv_skips_anthropic_template_placeholders(
    tmp_path: Path, monkeypatch
):
    import os

    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("FOO_BAR", raising=False)
    path = tmp_path / ".env"
    path.write_text("ANTHROPIC_AUTH_TOKEN=sk-ant-oat01-REPLACE_ME\nFOO_BAR=baz\n")
    n = load_dotenv(path)
    assert n == 1
    assert "ANTHROPIC_AUTH_TOKEN" not in os.environ
    assert os.environ["FOO_BAR"] == "baz"


def test_load_dotenv_respects_existing_env_vars(tmp_path: Path, monkeypatch):
    """Shell exports win — .env doesn't clobber an already-set variable."""
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "from-shell")
    path = tmp_path / ".env"
    path.write_text("ANTHROPIC_AUTH_TOKEN=from-file\n")
    n = load_dotenv(path)
    assert n == 0  # nothing written
    import os

    assert os.environ["ANTHROPIC_AUTH_TOKEN"] == "from-shell"


def test_load_dotenv_strips_quotes(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("Q1", raising=False)
    monkeypatch.delenv("Q2", raising=False)
    path = tmp_path / ".env"
    path.write_text('Q1="double-quoted"\nQ2=\'single-quoted\'\n')
    load_dotenv(path)
    import os

    assert os.environ["Q1"] == "double-quoted"
    assert os.environ["Q2"] == "single-quoted"


def test_load_dotenv_ignores_comments_and_blank_lines(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("REAL_KEY", raising=False)
    path = tmp_path / ".env"
    path.write_text(
        "# this is a comment\n"
        "\n"
        "REAL_KEY=value\n"
        "# REAL_KEY=ignored\n"
        "\n"
    )
    n = load_dotenv(path)
    assert n == 1
    import os

    assert os.environ["REAL_KEY"] == "value"


def test_load_dotenv_reads_utf8_comments_on_windows(tmp_path: Path, monkeypatch):
    import os

    monkeypatch.delenv("REAL_KEY", raising=False)
    path = tmp_path / ".env"
    path.write_text("# UTF-8 comment with dash \u2014 ok\nREAL_KEY=value\n", encoding="utf-8")
    n = load_dotenv(path)
    assert n == 1
    assert os.environ["REAL_KEY"] == "value"


def test_load_dotenv_ignores_malformed_lines(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GOOD_KEY", raising=False)
    path = tmp_path / ".env"
    path.write_text("not a key-value\nGOOD_KEY=ok\n=missing-key\n")
    n = load_dotenv(path)
    assert n == 1  # only GOOD_KEY (=missing-key has empty key, so skipped)
    import os

    assert os.environ["GOOD_KEY"] == "ok"


def test_load_dotenv_unwraps_claude_code_keychain_blob(tmp_path: Path, monkeypatch):
    """Real-world UX: user pastes the whole `security ... -w` output (JSON)
    into ANTHROPIC_AUTH_TOKEN. We auto-extract claudeAiOauth.accessToken."""
    import json
    import os

    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    blob = json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": "sk-ant-oat01-FAKE_BEARER",
                "refreshToken": "sk-ant-ort01-FAKE_REFRESH",
                "expiresAt": 9999999999000,
                "subscriptionType": "max",
                "rateLimitTier": "tier1",
            },
            "mcpOAuth": {"otherStuff": "ignored"},
        }
    )
    path = tmp_path / ".env"
    path.write_text(f"ANTHROPIC_AUTH_TOKEN={blob}\n")
    n = load_dotenv(path)
    assert n == 1
    assert os.environ["ANTHROPIC_AUTH_TOKEN"] == "sk-ant-oat01-FAKE_BEARER"


def test_load_dotenv_passes_non_anthropic_json_through_unchanged(tmp_path, monkeypatch):
    """Only ANTHROPIC_AUTH_TOKEN is unwrapped; other JSON values are left alone."""
    import os

    monkeypatch.delenv("CONFIG_BLOB", raising=False)
    path = tmp_path / ".env"
    path.write_text('CONFIG_BLOB={"key": "value"}\n')
    load_dotenv(path)
    assert os.environ["CONFIG_BLOB"] == '{"key": "value"}'


def test_load_dotenv_passes_malformed_anthropic_json_through_unchanged(tmp_path, monkeypatch):
    """If the JSON doesn't look like the Claude Code shape, leave it."""
    import json
    import os

    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    blob = json.dumps({"unrelated": "structure"})
    path = tmp_path / ".env"
    path.write_text(f"ANTHROPIC_AUTH_TOKEN={blob}\n")
    load_dotenv(path)
    # Unchanged — the SDK will then complain about an invalid bearer.
    assert os.environ["ANTHROPIC_AUTH_TOKEN"] == blob
