"""Configuration loading. Priority: config.yaml > env / .env > code defaults."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
try:
    from pydantic import Field
    from pydantic_settings import BaseSettings
except ImportError:
    class _FieldDefault:
        def __init__(self, default: Any = None, alias: Optional[str] = None):
            self.default = default
            self.alias = alias

    def Field(default: Any = None, alias: Optional[str] = None) -> _FieldDefault:
        return _FieldDefault(default=default, alias=alias)

    class BaseSettings:
        """Fallback for a broken pydantic install: annotations + Field + env lookup."""

        def __init__(self, **kwargs: Any):
            annotations = getattr(self.__class__, "__annotations__", {})
            for name in annotations:
                raw_default = getattr(self.__class__, name, None)
                alias = None
                default = raw_default
                if isinstance(raw_default, _FieldDefault):
                    alias = raw_default.alias
                    default = raw_default.default
                raw_value = kwargs.get(name)
                if raw_value is None and alias:
                    raw_value = os.environ.get(alias)
                if raw_value is None:
                    raw_value = default
                if annotations[name] is bool and isinstance(raw_value, str):
                    raw_value = raw_value.lower() in ("1", "true", "yes", "on")
                setattr(self, name, raw_value)

_CONFIG_FILE = Path(__file__).parent.parent / "config.yaml"


def _load_yaml_config() -> Dict[str, Any]:
    if not _CONFIG_FILE.exists():
        return {}
    with open(_CONFIG_FILE, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def _flatten_yaml(data: Dict[str, Any]) -> Dict[str, str]:
    """Flatten nested YAML into env-var format for pydantic-settings.

    Two formats: (1) openai/app structure; (2) top-level models structure.
    """
    flat: Dict[str, str] = {}

    openai_section = data.get("openai") or {}
    if openai_section.get("api_key") is not None:
        for (section, key), env_name in [
            (("openai", "api_key"), "OPENAI_API_KEY"),
            (("openai", "model"), "OPENAI_MODEL"),
            (("openai", "base_url"), "OPENAI_BASE_URL"),
        ]:
            value = data.get(section[0], {}).get(section[1])
            if value is not None:
                flat[env_name] = str(value)
        app_section = data.get("app") or {}
        if app_section.get("mock_mode") is not None:
            flat["MOCK_MODE"] = str(app_section["mock_mode"]).lower() in ("true", "1")
        if app_section.get("output_dir") is not None:
            flat["OUTPUT_DIR"] = str(app_section["output_dir"])
        return flat

    # 格式 2：顶层 models
    models_section = data.get("models")
    if isinstance(models_section, dict) and models_section:
        key_list = list(models_section.keys())
        default_id = str(data.get("default_model") or key_list[0]).strip()
        entry = None
        for k in models_section:
            if str(k).strip() == default_id:
                entry = models_section[k]
                break
        if entry is None:
            entry = models_section.get(key_list[0])
        if isinstance(entry, dict):
            raw_key = (entry.get("api_key") or "").strip()
            raw_url = (str(entry.get("base_url") or "https://api.openai.com/v1")).strip()
            flat["OPENAI_API_KEY"] = raw_key
            flat["OPENAI_BASE_URL"] = raw_url
            flat["OPENAI_MODEL"] = default_id
        app_section = data.get("app") or {}
        flat["MOCK_MODE"] = "true" if (str(app_section.get("mock_mode", False)).lower() in ("true", "1")) else "false"
        flat["OUTPUT_DIR"] = str(app_section.get("output_dir") or "outputs")
    return flat


# 注入 YAML 到 env：models 格式强制覆盖(保证 config.yaml key 生效)，否则仅 setdefault。
_yaml_data = _load_yaml_config()
_yaml_flat = _flatten_yaml(_yaml_data)
_using_models_format = isinstance(_yaml_data.get("models"), dict) and _yaml_data.get("models") and ("openai" not in _yaml_data or not (_yaml_data.get("openai") or {}).get("api_key"))
for _k, _v in _yaml_flat.items():
    if _using_models_format and _v:
        os.environ[_k] = _v
    else:
        os.environ.setdefault(_k, _v)

# Backward-compatible mock flag documented by AGENTS.md / README.
# Explicit environment choice wins over config.yaml defaults.
if os.environ.get("MOCK_LLM") is not None:
    os.environ["MOCK_MODE"] = os.environ["MOCK_LLM"]


# 让 LLM endpoint 主机绕过代理：中转端点可直连，本地代理反而是 "Connection error" 的根源。
# 把 config.yaml 所有 base_url 主机加进 NO_PROXY。LLM_DISABLE_PROXY_BYPASS=1 可关闭。
def _bypass_proxy_for_llm_endpoints() -> None:
    if str(os.environ.get("LLM_DISABLE_PROXY_BYPASS", "")).strip().lower() in ("1", "true", "yes"):
        return
    from urllib.parse import urlparse

    urls: list = []

    def _collect(section: Any) -> None:
        if isinstance(section, dict):
            for entry in section.values():
                if isinstance(entry, dict) and entry.get("base_url"):
                    urls.append(str(entry["base_url"]))

    # models 区块 + 顶层(防模型条目漏嵌到 models: 下)
    _collect(_yaml_data.get("models"))
    _collect(_yaml_data)
    openai_section = _yaml_data.get("openai") or {}
    if openai_section.get("base_url"):
        urls.append(str(openai_section["base_url"]))
    if os.environ.get("OPENAI_BASE_URL"):
        urls.append(os.environ["OPENAI_BASE_URL"])

    hosts = set()
    for u in urls:
        try:
            host = urlparse(u if "://" in u else f"https://{u}").hostname
        except ValueError:
            host = None
        if host:
            hosts.add(host)
    if not hosts:
        return

    for var in ("NO_PROXY", "no_proxy"):
        existing = [x.strip() for x in os.environ.get(var, "").split(",") if x.strip()]
        merged = existing + [h for h in sorted(hosts) if h not in existing]
        os.environ[var] = ",".join(merged)


_bypass_proxy_for_llm_endpoints()


class Settings(BaseSettings):
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o", alias="OPENAI_MODEL")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1", alias="OPENAI_BASE_URL"
    )
    mock_mode: bool = Field(default=True, alias="MOCK_MODE")
    output_dir: str = Field(default="outputs", alias="OUTPUT_DIR")

    # LLM 连接韧性：重试 + 连接错误熔断（应对 flaky proxy）
    llm_max_retries: int = Field(default=4, alias="LLM_MAX_RETRIES")
    llm_retry_base_delay: float = Field(default=1.0, alias="LLM_RETRY_BASE_DELAY")
    llm_retry_max_delay: float = Field(default=30.0, alias="LLM_RETRY_MAX_DELAY")
    # 连续连接失败累计到此阈值即打开熔断器（0=关闭）
    llm_circuit_threshold: int = Field(default=20, alias="LLM_CIRCUIT_THRESHOLD")
    # 熔断打开后冷却秒数，期间调用立即抛 LLMCircuitOpenError
    llm_circuit_cooldown: float = Field(default=60.0, alias="LLM_CIRCUIT_COOLDOWN")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "populate_by_name": True,
    }

    def is_api_configured(self) -> bool:
        return bool(self.openai_api_key) and self.openai_api_key != "your_api_key_here"

    def summary(self) -> str:
        """Summary of the current configuration (does not expose the full API Key)"""
        key_display = (
            f"{self.openai_api_key[:8]}...{self.openai_api_key[-4:]}"
            if self.is_api_configured()
            else "not configured"
        )
        mode = "Mock mode" if self.mock_mode else "Real API"
        return (
            f"model={self.openai_model} | "
            f"API Key={key_display} | "
            f"run mode={mode} | "
            f"output dir={self.output_dir}"
        )


settings = Settings()


def _get_models_map() -> Dict[str, str]:
    """Read the "name -> model id" mapping from config.yaml. Supports the openai.models or top-level models format."""
    data = _load_yaml_config()
    raw = data.get("openai", {}).get("models")
    if isinstance(raw, dict) and raw:
        return {str(k).strip(): str(v).strip() for k, v in raw.items() if v}
    raw = data.get("models")
    if isinstance(raw, dict) and raw:
        return {str(k).strip(): str(v.get("model") or k).strip() if isinstance(v, dict) else str(k).strip()
                for k, v in raw.items()}
    return {}


def resolve_model(name: Optional[str]) -> str:
    """Resolve the model name: if an alias is configured in openai.models, return the corresponding id; otherwise return the default or the name as-is."""
    raw = name or settings.openai_model
    models_map = _get_models_map()
    return models_map.get(raw, raw)


def model_connection(model: str) -> Dict[str, str]:
    """Resolve a per-model endpoint/key without changing the global default client."""
    entries = _load_yaml_config().get("models") or {}
    for name, entry in entries.items():
        if isinstance(entry, dict) and model in (str(name), str(entry.get("model") or name)):
            return {"api_key": entry.get("api_key") or settings.openai_api_key,
                    "base_url": entry.get("base_url") or settings.openai_base_url or "https://api.openai.com/v1"}
    return {"api_key": settings.openai_api_key,
            "base_url": settings.openai_base_url or "https://api.openai.com/v1"}
