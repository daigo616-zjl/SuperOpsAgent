from typing import Any

import app.core.llm_factory as llm_factory_module
from app.config import Settings, config
from app.core.llm_factory import LLMFactory


def test_llm_api_base_defaults_to_configured_gateway() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.llm_api_base == "https://llmx.pandaaiquant.com/v1"


def test_qwen_factory_passes_configured_api_base(monkeypatch) -> None:
    captured: list[dict[str, Any]] = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)

    monkeypatch.setattr(llm_factory_module, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(config, "llm_api_base", "https://example.test/v1")
    monkeypatch.setattr(config, "llm_api_key", "test-key")

    LLMFactory.create_qwen_chat_model(
        model="test-model",
        temperature=0.1,
        streaming=True,
        max_tokens=1200,
        enable_thinking=False,
    )

    primary = captured[0]
    assert primary["base_url"] == "https://example.test/v1"
    assert primary["api_key"].get_secret_value() == "test-key"
    assert primary["model"] == "test-model"
    assert primary["temperature"] == 0.1
    assert primary["streaming"] is True
    assert primary["max_tokens"] == 1200
    assert primary["extra_body"] == {"enable_thinking": False}

    assert len(captured) == 2
    fallback = captured[1]
    assert fallback["model"] == config.llm_fallback_model
    assert fallback["base_url"] == "https://example.test/v1"


def test_rag_generation_defaults_are_conservative() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.rag_top_k == 5
    assert settings.rag_temperature == 0.1
    assert settings.rag_max_tokens == 1200
    assert settings.rag_enable_thinking is False


def test_retrieval_evaluation_defaults() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.eval_recall_k == 20
    assert settings.eval_hit_k == 5
