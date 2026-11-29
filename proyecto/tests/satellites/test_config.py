from satellites.config import Settings


def test_settings_reads_groq_configuration(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")

    settings = Settings.from_env()

    assert settings.ai_provider == "groq"
    assert settings.groq_api_key == "gsk-test-key"
    assert settings.groq_model == "openai/gpt-oss-120b"
