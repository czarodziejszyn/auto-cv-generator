from auto_cv_generator import llm


def test_critic_chain_excludes_lite_models(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda *_: None)
    monkeypatch.delenv("CV_CRITIC_MODEL", raising=False)
    monkeypatch.setenv("CV_MODEL", "google_genai:a-flash, google_genai:b-flash-lite")
    assert llm.model_specs() == ["google_genai:a-flash", "google_genai:b-flash-lite"]
    assert llm.model_specs("critic") == ["google_genai:a-flash"]
    monkeypatch.setenv("CV_CRITIC_MODEL", "openai:gpt-x")
    assert llm.model_specs("critic") == ["openai:gpt-x"]


def test_only_lite_models_still_gives_a_critic(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda *_: None)
    monkeypatch.delenv("CV_CRITIC_MODEL", raising=False)
    monkeypatch.setenv("CV_MODEL", "google_genai:x-lite")
    assert llm.model_specs("critic") == ["google_genai:x-lite"]
