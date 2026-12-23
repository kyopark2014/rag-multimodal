import logging
import os

from fastapi import APIRouter, Request
from pydantic import BaseModel

try:
    from application import utils
    from application.api.routes_auth import get_optional_user_id, local_auth_bypass_enabled
except ImportError:
    import utils
    from routes_auth import get_optional_user_id, local_auth_bypass_enabled  # type: ignore

logger = logging.getLogger("routes_config")

router = APIRouter(prefix="/api/config", tags=["config"])

_APPLICATION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS = [
    "Claude 4.6 Sonnet",
    "Claude 5.6 Opus",
    "Claude 5.6 Sonnet",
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


def load_capability_list_from_path(path: str) -> list[str]:
    """Read a mcp.list / skills.list file, sorted alphabetically (case-insensitive).

    Sorted here, not in the file: per-user skills.list is append-only (new
    builtin / discovered skills are added at the end), so the file order drifts.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            names = [
                line.strip()
                for line in f
                if line.strip() and not line.strip().startswith("#")
            ]
        return sorted(names, key=lambda n: (n.casefold(), n))
    except FileNotFoundError:
        logger.warning("Capability list not found: %s", path)
        return []


def load_capability_list(filename: str) -> list[str]:
    path = os.path.join(_APPLICATION_DIR, filename)
    return load_capability_list_from_path(path)


class DefaultsPatch(BaseModel):
    default_skills: list[str] | None = None
    default_mcp_servers: list[str] | None = None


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
    # Per-user Settings (model / Guardrail / Memory) shared by all tasks.
    flags = utils.get_user_task_feature_flags(session_user)
    preferred_model = utils.get_user_preferred_model(session_user)
    default_model = preferred_model or DEFAULT_MODEL
    if default_model not in MODELS:
        default_model = DEFAULT_MODEL
    return {
        "projectName": config.get("projectName", "rag-multimodal"),
        "google_client_id": "",
        "local_auth_bypass": local_auth_bypass_enabled(request),
        "is_admin": False,
        "skills": skill_options,
        "mcp_servers": mcp_options,
        "models": MODELS,
        "default_model": default_model,
        "default_skills": default_skills,
        "default_mcp_servers": default_mcp,
        "default_guardrail_enabled": flags["guardrail_enabled"],
        "default_memory_enabled": flags["memory_enabled"],
        # Project base: docs/{projectName}/ ; with session: docs/{projectName}/{user_id}/
        "s3_docs_prefix": (
            utils.user_docs_s3_prefix(session_user) + "/"
            if session_user
            else utils.docs_s3_prefix() + "/"
        ),
        "s3_docs_prefix_project": utils.docs_s3_prefix() + "/",
    }
