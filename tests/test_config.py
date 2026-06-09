from __future__ import annotations

from types import SimpleNamespace

from app import config


def test_get_setting_prefers_local_settings_over_environment(monkeypatch):
    monkeypatch.setattr(config, "_local_settings", SimpleNamespace(SAMPLE_SETTING="local-value"))
    monkeypatch.setenv("SAMPLE_SETTING", "env-value")

    assert config.get_setting("SAMPLE_SETTING") == "local-value"


def test_get_setting_uses_environment_when_local_missing(monkeypatch):
    monkeypatch.setattr(config, "_local_settings", SimpleNamespace())
    monkeypatch.setenv("SAMPLE_SETTING", "env-value")

    assert config.get_setting("SAMPLE_SETTING") == "env-value"


def test_get_setting_prefers_local_alias_over_environment(monkeypatch):
    monkeypatch.setattr(config, "_local_settings", SimpleNamespace(OPENAI_API_KEY="local-alias-key"))
    monkeypatch.setenv("DOCUMENT_RETRIEVAL_LLM_API_KEY", "env-key")

    assert config.resolve_llm_api_key() == "local-alias-key"


def test_placeholder_values_are_ignored(monkeypatch):
    monkeypatch.setattr(
        config,
        "_local_settings",
        SimpleNamespace(DOCUMENT_RETRIEVAL_LLM_BASE_URL="https://your-openai-compatible-base-url/v1"),
    )
    monkeypatch.setenv("OPENAI_BASE_URL", "https://real.example/v1")

    assert config.get_str("DOCUMENT_RETRIEVAL_LLM_BASE_URL", "default", env_names=("OPENAI_BASE_URL",)) == "https://real.example/v1"


def test_resolve_llm_api_key_uses_local_or_environment(monkeypatch):
    monkeypatch.setattr(config, "_local_settings", SimpleNamespace(DOCUMENT_RETRIEVAL_LLM_API_KEY="local-key"))
    monkeypatch.setenv("DOCUMENT_RETRIEVAL_LLM_API_KEY", "env-key")

    assert config.resolve_llm_api_key() == "local-key"

    monkeypatch.setattr(config, "_local_settings", SimpleNamespace())
    assert config.resolve_llm_api_key() == "env-key"


def test_resolve_llm_api_key_accepts_generic_api_key(monkeypatch):
    monkeypatch.setattr(config, "_local_settings", SimpleNamespace())
    monkeypatch.delenv("DOCUMENT_RETRIEVAL_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("API_KEY", "generic-key")

    assert config.resolve_llm_api_key() == "generic-key"
