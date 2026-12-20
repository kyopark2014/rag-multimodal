import ipaddress
import logging
import os
import socket
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Request
from pydantic import BaseModel

try:
    from application import utils
    from application.api.routes_auth import get_optional_user_id, local_auth_bypass_enabled
    from application.llm_gateway_models import ui_models_for_gateway_ids
except ImportError:
    import utils
    from routes_auth import get_optional_user_id, local_auth_bypass_enabled  # type: ignore
    from llm_gateway_models import ui_models_for_gateway_ids  # type: ignore

logger = logging.getLogger("routes_config")

router = APIRouter(prefix="/api/config", tags=["config"])

_APPLICATION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS = [
    "Claude 4.6 Sonnet",
    "Claude 5.5 Opus",
    "Claude 5.5 Sonnet",
    "Claude 5.0 Sonnet",
    "Claude 5.0 Opus",
    "Claude Fable 5",
    "Claude Fable 5.1",
    "Claude 4.8 Opus",
    "Claude 4.7 Opus",
    "Claude 4.6 Opus",
    "Claude 4.5 Opus",
    "Claude 4.5 Sonnet",
    "Claude 4.5 Haiku",
    "OpenAI GPT 5.4",
    "OpenAI GPT 5.5",
    "OpenAI GPT 6.3 Astra",
    "OpenAI GPT 6.2 Astra",
    "OpenAI GPT 6.2 Sol",
    "OpenAI GPT 6 Astra",
    "OpenAI GPT 6.1 Sol",
    "OpenAI GPT 6 Sol",
    "OpenAI GPT 6 Luna",
    "OpenAI GPT 5.6 Sol",
    "OpenAI GPT 5.6 Terra",
    "OpenAI GPT 5.6 Luna",
    "OpenAI OSS 120B",
    "OpenAI OSS 20B",
    "Nova 2 Lite",
    "Nova Premier",
    "Nova Pro",
    "Nova Lite",
    "Nova Micro",
]

DEFAULT_MODEL = "Claude 5.0 Sonnet"
DEFAULT_GATEWAY_MODEL = "Claude 5.0 Sonnet"


def load_capability_list_from_path(path: str) -> list[str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return [
                line.strip()
                for line in f
                if line.strip() and not line.strip().startswith("#")
            ]
    except FileNotFoundError:
        logger.warning("Capability list not found: %s", path)
        return []


def load_capability_list(filename: str) -> list[str]:
    path = os.path.join(_APPLICATION_DIR, filename)
    return load_capability_list_from_path(path)


class DefaultsPatch(BaseModel):
    default_skills: list[str] | None = None
    default_mcp_servers: list[str] | None = None


class LlmGatewaySettings(BaseModel):
    url: str = ""
    key: str = ""


def _llm_gateway_from_config() -> tuple[str, str]:
    cfg = utils.load_config()
    url = (cfg.get("llm_gateway_url") or "").strip().rstrip("/")
    key = (cfg.get("llm_gateway_key") or "").strip()
    return url, key


def _save_llm_gateway(url: str, key: str | None = None) -> None:
    """Persist gateway URL; update key only when a non-empty value is provided."""
    updates: dict[str, str] = {
        "llm_gateway_url": url.rstrip("/"),
    }
    if key:
        updates["llm_gateway_key"] = key
    utils.persist_config_updates(updates)


def _gateway_allowed_hosts() -> list[str]:
    """Optional host allowlist (LLM_GATEWAY_ALLOWED_HOSTS, comma separated).

    An entry starting with "." matches any subdomain (".example.com").
    """
    raw = os.environ.get("LLM_GATEWAY_ALLOWED_HOSTS", "")
    return [h.strip().lower() for h in raw.split(",") if h.strip()]


def _host_allowed(host: str, allowed: list[str]) -> bool:
    return any(
        host == a or (a.startswith(".") and host.endswith(a)) for a in allowed
    )


def _insecure_local_allowed() -> bool:
    """Local dev only (ALLOW_LOCAL_AUTH_BYPASS); never derived from the request."""
    return os.environ.get("ALLOW_LOCAL_AUTH_BYPASS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _validate_gateway_url(url: str, *, allow_insecure_local: bool = False) -> str:
    """Return an error message when ``url`` is not an acceptable gateway URL."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return "올바르지 않은 URL입니다."
    if parts.username or parts.password:
        return "URL에 인증 정보를 포함할 수 없습니다."
    if not host:
        return "올바르지 않은 URL입니다."
    if parts.scheme != "https" and not (allow_insecure_local and parts.scheme == "http"):
        return "https URL만 사용할 수 있습니다."
    if allow_insecure_local:
        return ""  # local dev (ALLOW_LOCAL_AUTH_BYPASS): skip host/IP checks
    allowed = _gateway_allowed_hosts()
    if allowed and not _host_allowed(host, allowed):
        return "허용되지 않은 gateway 호스트입니다."
    try:
        infos = socket.getaddrinfo(host, port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        return "호스트를 확인할 수 없습니다."
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            return "사설/루프백/링크로컬 주소는 사용할 수 없습니다."
    return ""


def _probe_llm_gateway(url: str, key: str, *, timeout: float = 15.0) -> dict:
    models_url = f"{url.rstrip('/')}/v1/models"
    try:
        with httpx.Client(timeout=timeout, follow_redirects=False) as client:
            response = client.get(
                models_url,
                headers={"Authorization": f"Bearer {key}"},
            )
        if response.status_code >= 400:
            return {
                "ok": False,
                "message": f"모델 확인 실패 (HTTP {response.status_code})",
                "models": [],
                "ui_models": [],
            }
        payload = response.json()
        models = [
            item.get("id")
            for item in (payload.get("data") or [])
            if isinstance(item, dict) and item.get("id")
        ]
        ui_models = ui_models_for_gateway_ids(models, preferred_order=MODELS)
        return {
            "ok": True,
            "message": (
                f"모델 {len(ui_models)}개 확인됨"
                if ui_models
                else f"등록 모델 {len(models)}개 (UI 매핑 없음)"
            ),
            "models": models,
            "ui_models": ui_models,
        }
    except Exception as exc:
        logger.exception("LLM Gateway verify error")
        return {
            "ok": False,
            "message": f"모델 확인 요청 실패: {exc}",
            "models": [],
            "ui_models": [],
        }


def _gateway_ui_models() -> list[str]:
    url, key = _llm_gateway_from_config()
    if not url or not key:
        return []
    result = _probe_llm_gateway(url, key, timeout=5.0)
    if result.get("ok") and result.get("ui_models"):
        return result["ui_models"]
    return ui_models_for_gateway_ids(None, preferred_order=MODELS)


@router.get("")
def get_config(request: Request):
    session_user = get_optional_user_id(request)
    if session_user:
        skills_path = utils.ensure_user_skills_list(session_user)
        skill_options = load_capability_list_from_path(skills_path)
    else:
        skill_options = load_capability_list("skills.list")
    mcp_options = load_capability_list("mcp.list")
    default_skills, default_mcp = utils.get_initial_tool_defaults()
    default_skills = [s for s in default_skills if s in skill_options]
    default_mcp = [m for m in default_mcp if m in mcp_options]
    if not default_skills and "skill-creator" in skill_options:
        default_skills = ["skill-creator"]
    config = utils.load_config()
    gateway_url, gateway_key = _llm_gateway_from_config()
    gateway_configured = bool(gateway_url and gateway_key)
    gateway_models = _gateway_ui_models()
    default_gateway_model = (
        DEFAULT_GATEWAY_MODEL
        if DEFAULT_GATEWAY_MODEL in gateway_models
        else (gateway_models[0] if gateway_models else DEFAULT_MODEL)
    )
    # Per-user Settings (model / Guardrail / Memory / LLM Gateway) shared by all tasks.
    flags = utils.get_user_task_feature_flags(session_user)
    preferred_model = utils.get_user_preferred_model(session_user)
    default_model = preferred_model or DEFAULT_MODEL
    if default_model not in MODELS and default_model not in gateway_models:
        default_model = DEFAULT_MODEL
    return {
        "projectName": config.get("projectName", "rag-multimodal"),
        "google_client_id": "",
        "local_auth_bypass": local_auth_bypass_enabled(request),
        "is_admin": False,
        "skills": skill_options,
        "mcp_servers": mcp_options,
        "models": MODELS,
        "gateway_models": gateway_models,
        "default_model": default_model,
        "default_gateway_model": default_gateway_model,
        "default_skills": default_skills,
        "default_mcp_servers": default_mcp,
        "default_guardrail_enabled": flags["guardrail_enabled"],
        "default_memory_enabled": flags["memory_enabled"],
        "default_llm_gateway_enabled": (
            flags["llm_gateway_enabled"] and gateway_configured
        ),
        "llm_gateway_configured": gateway_configured,
        # Project base: docs/{projectName}/ ; with session: docs/{projectName}/{user_id}/
        "s3_docs_prefix": (
            utils.user_docs_s3_prefix(session_user) + "/"
            if session_user
            else utils.docs_s3_prefix() + "/"
        ),
        "s3_docs_prefix_project": utils.docs_s3_prefix() + "/",
    }


@router.get("/llm-gateway")
def get_llm_gateway():
    """Any logged-in user. Never returns the secret key to the browser."""
    url, key = _llm_gateway_from_config()
    return {
        "url": url,
        "configured": bool(url and key),
        "key_configured": bool(key),
    }


@router.post("/llm-gateway/verify")
def verify_llm_gateway(
    request: Request,
    body: LlmGatewaySettings | None = None,
):
    """Probe gateway /v1/models; save on success.

    Empty ``key`` keeps the stored key, but only when the URL is unchanged:
    the stored key is never sent to a different URL. The key is never
    included in the response.
    """
    stored_url, stored_key = _llm_gateway_from_config()
    if body is not None:
        url = (body.url or "").strip().rstrip("/") or stored_url
        submitted_key = (body.key or "").strip()
        key = submitted_key or stored_key
        key_provided = bool(submitted_key)
    else:
        url, key = stored_url, stored_key
        key_provided = False

    if not url or not key:
        return {
            "ok": False,
            "message": "url과 key가 모두 필요합니다. (Key는 비워두면 기존 값을 사용합니다)",
            "models": [],
            "ui_models": [],
        }

    url_changed = url != stored_url
    if url_changed:
        if not key_provided:
            return {
                "ok": False,
                "message": "URL을 변경하려면 Key도 함께 입력해야 합니다.",
                "models": [],
                "ui_models": [],
            }
        error = _validate_gateway_url(
            url, allow_insecure_local=_insecure_local_allowed()
        )
        if error:
            logger.warning("LLM gateway URL rejected (by=%s): %s", "-", error)
            return {"ok": False, "message": error, "models": [], "ui_models": []}

    result = _probe_llm_gateway(url, key)
    if result.get("ok"):
        _save_llm_gateway(url, key if key_provided else None)
        logger.info(
            "LLM gateway config saved by=%s url_changed=%s key_updated=%s",
            "-",
            url_changed,
            key_provided,
        )
    return result



@router.patch("/defaults")
def patch_defaults(body: DefaultsPatch):
    utils.save_favorite_tools(
        skills=body.default_skills,
        mcp_servers=body.default_mcp_servers,
    )
    return {"ok": True}
