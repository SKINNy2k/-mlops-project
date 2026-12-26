import pytest

from agent.config import AgentSettings, ConfigurationError, ToolMode

BASE_ENV = {
    "OLLAMA_BASE_URL": "http://ollama.llm-infra.svc.cluster.local:11434/",
    "OLLAMA_MODEL": "qwen3:1.7b",
    "PREDICTION_API_URL": "http://iris-api.mlops.svc.cluster.local",
}


def test_reads_required_variables_and_defaults():
    settings = AgentSettings.from_env(BASE_ENV)
    assert settings.ollama_base_url == "http://ollama.llm-infra.svc.cluster.local:11434"  # trailing slash removed
    assert settings.ollama_model == "qwen3:1.7b"
    assert settings.prediction_api_url == "http://iris-api.mlops.svc.cluster.local"
    assert settings.agent_timeout == 120.0
    assert settings.prediction_timeout == 10.0
    assert settings.tool_mode is ToolMode.AUTO
    assert settings.think is False


def test_optional_variables_are_parsed():
    env = {**BASE_ENV, "AGENT_TIMEOUT": "30", "PREDICTION_TIMEOUT": "2.5", "AGENT_TOOL_MODE": "json",
           "OLLAMA_THINK": "true", "AGENT_MAX_TOOL_ROUNDS": "5", "AGENT_LOG_LEVEL": "debug"}
    settings = AgentSettings.from_env(env)
    assert settings.agent_timeout == 30.0
    assert settings.prediction_timeout == 2.5
    assert settings.tool_mode is ToolMode.JSON
    assert settings.think is True
    assert settings.max_tool_rounds == 5
    assert settings.log_level == "DEBUG"


def test_missing_required_variables_are_named():
    with pytest.raises(ConfigurationError) as excinfo:
        AgentSettings.from_env({"OLLAMA_MODEL": "qwen3:1.7b"})
    message = str(excinfo.value)
    assert "OLLAMA_BASE_URL" in message and "PREDICTION_API_URL" in message
    assert "OLLAMA_MODEL" not in message


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OLLAMA_BASE_URL", "ollama:11434"),                       # no scheme
        ("OLLAMA_BASE_URL", "http://user:secret@ollama:11434"),   # credentials in URL
        ("PREDICTION_API_URL", "ftp://iris-api"),
        ("AGENT_TIMEOUT", "-1"),
        ("AGENT_TOOL_MODE", "magic"),
        ("OLLAMA_MODEL", "qwen3 1.7b"),
    ],
)
def test_invalid_values_are_rejected_without_echoing_them(name, value):
    with pytest.raises(ConfigurationError) as excinfo:
        AgentSettings.from_env({**BASE_ENV, name: value})
    assert name in str(excinfo.value)
    assert "secret" not in str(excinfo.value)


def test_blank_optional_variable_uses_default():
    settings = AgentSettings.from_env({**BASE_ENV, "AGENT_TIMEOUT": "  "})
    assert settings.agent_timeout == 120.0
