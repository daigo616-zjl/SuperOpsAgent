"""LLM factory for the configured OpenAI-compatible gateway."""

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.config import config
from app.core.llm_resilience import ResilientChatModel, build_resilient_model


class LLMFactory:
    """Create chat clients for the configured DeepSeek-compatible gateway."""

    @staticmethod
    def _create_client(
        *,
        model: str,
        temperature: float,
        streaming: bool,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> ChatOpenAI:
        extra_body = {}
        if enable_thinking is not None:
            extra_body["enable_thinking"] = enable_thinking
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            streaming=streaming,
            max_tokens=max_tokens,
            base_url=base_url or config.llm_api_base,
            api_key=SecretStr(api_key or config.llm_api_key),
            extra_body=extra_body or None,
        )

    @staticmethod
    def create_chat_model(
        model: str | None = None,
        temperature: float = 0.7,
        streaming: bool = True,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> ResilientChatModel:
        model = model or config.llm_model
        resolved_base_url = base_url or config.llm_api_base
        llm = LLMFactory._create_client(
            model=model,
            temperature=temperature,
            streaming=streaming,
            base_url=resolved_base_url,
            api_key=api_key,
        )
        fallback = None
        if config.llm_fallback_model and config.llm_fallback_model != model:
            fallback = LLMFactory._create_client(
                model=config.llm_fallback_model,
                temperature=temperature,
                streaming=streaming,
                base_url=resolved_base_url,
                api_key=api_key,
            )
        return build_resilient_model(
            llm,
            model_name=model,
            timeout=config.llm_timeout,
            max_retries=config.llm_max_retries,
            max_concurrency=config.llm_max_concurrency,
            min_interval=config.llm_min_interval,
            failure_threshold=config.llm_circuit_failure_threshold,
            recovery_timeout=config.llm_circuit_recovery_timeout,
            retry_backoff=config.llm_retry_backoff,
            fallback=fallback,
        )

    @staticmethod
    def create_qwen_chat_model(
        model: str,
        temperature: float = 0.7,
        streaming: bool = False,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        stall_seconds: float | None = None,
    ) -> ResilientChatModel:
        """Create a chat client through the configured OpenAI-compatible gateway."""
        resolved_timeout = timeout if timeout is not None else config.llm_timeout
        resolved_retries = max_retries if max_retries is not None else config.llm_max_retries
        resolved_base_url = base_url or config.llm_api_base
        llm = LLMFactory._create_client(
            model=model,
            temperature=temperature,
            streaming=streaming,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            base_url=resolved_base_url,
            api_key=api_key,
        )
        fallback = None
        if config.llm_fallback_model and config.llm_fallback_model != model:
            fallback = LLMFactory._create_client(
                model=config.llm_fallback_model,
                temperature=temperature,
                streaming=streaming,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                base_url=resolved_base_url,
                api_key=api_key,
            )
        return build_resilient_model(
            llm,
            model_name=model,
            timeout=resolved_timeout,
            max_retries=resolved_retries,
            max_concurrency=config.llm_max_concurrency,
            min_interval=config.llm_min_interval,
            failure_threshold=config.llm_circuit_failure_threshold,
            recovery_timeout=config.llm_circuit_recovery_timeout,
            retry_backoff=config.llm_retry_backoff,
            fallback=fallback,
            stall_timeout=stall_seconds,
        )


llm_factory = LLMFactory()
