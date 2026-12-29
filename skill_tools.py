"""Read-only skill loader tools for agent657."""

from __future__ import annotations

import re
from pathlib import Path

from utils import WORK_DIR

SKILLS_DIR = Path(__file__).resolve().parent / "skills"
MAX_SKILL_CHARS = 8000
_SAFE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _resolve_skills_root() -> Path:
    """Returns the repository skills/ directory, falling back to WORK_DIR/skills."""
    if SKILLS_DIR.is_dir():
        return SKILLS_DIR.resolve()
    return (WORK_DIR / "skills").resolve()


def _strip_frontmatter(text: str) -> str:
    """Strips optional YAML frontmatter to save tokens for smaller local models."""
    if not text.startswith("---"):
        return text.strip()
    parts = text.split("---", 2)
    if len(parts) == 3:
        return parts[2].strip()
    return text.strip()


def load_skill(name: str) -> str:
    """Load instructions from skills/<name>/SKILL.md (read-only).

    Args:
        name: Skill folder name inside skills/ (e.g. 'django-app-changes').
    """
    skill_name = (name or "").strip().lower()
    if not skill_name:
        return "Error: Please provide a skill name (e.g. 'django-app-changes')."
    if not _SAFE_NAME_RE.match(skill_name):
        return (
            f"Error: Invalid skill name '{name}'. "
            "Use lowercase letters, digits, hyphens, or underscores only."
        )

    root = _resolve_skills_root()
    skill_file = (root / skill_name / "SKILL.md").resolve()

    if root not in skill_file.parents:
        return f"Error: Skill path for '{name}' escapes the skills directory."

    if not skill_file.is_file():
        available = []
        if root.is_dir():
            available = sorted(
                d.name
                for d in root.iterdir()
                if d.is_dir() and (d / "SKILL.md").is_file()
            )
        hint = f" Available skills: {', '.join(available)}." if available else " No skills found."
        return f"Error: Skill '{skill_name}' not found.{hint}"

    try:
        raw = skill_file.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"Error reading skill '{skill_name}': {exc}"

    body = _strip_frontmatter(raw)
    if len(body) > MAX_SKILL_CHARS:
        body = body[:MAX_SKILL_CHARS] + "... [truncated]"

    return f"Skill: {skill_name} {body}"
