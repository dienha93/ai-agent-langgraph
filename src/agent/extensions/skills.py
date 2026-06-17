"""Agent Skills — progressive disclosure pattern.

Auto-discovers all SKILL.md files from a configured directory.
- Startup: injects skill catalog (name + description only, ~100 tokens/skill)
- On demand: LLM calls load_skill(name) to get full instructions (~2000 tokens)

SKILL.md format:
    ---
    name: airflow-troubleshooting
    description: Diagnose Airflow DAG failures. Use when investigating Airflow issues.
    ---
    ## Investigation steps
    1. Check DAG status...
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import structlog

logger = structlog.get_logger("skills")


@dataclass
class Skill:
    name: str
    description: str
    path: Path          # path to SKILL.md
    _body: str = ""     # cached body (loaded on demand)


def _parse_skill_md(path: Path) -> Skill | None:
    """Parse a SKILL.md file. Returns None if invalid."""
    try:
        content = path.read_text(encoding="utf-8")
    except Exception:
        return None

    # Extract YAML frontmatter between --- delimiters
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)", content, re.DOTALL)
    if not match:
        return None

    frontmatter, body = match.group(1), match.group(2).strip()

    # Parse name and description (simple key: value extraction)
    name = re.search(r"^name:\s*(.+)$", frontmatter, re.MULTILINE)
    description = re.search(r"^description:\s*(.+)$", frontmatter, re.MULTILINE)

    if not name or not description:
        return None

    skill = Skill(
        name=name.group(1).strip().strip('"\''),
        description=description.group(1).strip().strip('"\''),
        path=path,
    )
    skill._body = body
    return skill


class SkillManager:
    """Auto-discovers all SKILL.md files from a directory.

    Usage:
        manager = SkillManager("skills/")
        # At startup: inject catalog into system prompt
        catalog = manager.get_catalog_prompt()
        # On demand: LLM calls this tool
        tool = manager.as_tool()
    """

    def __init__(self, skills_path: str = "skills") -> None:
        self._path = Path(skills_path)
        self._skills: dict[str, Skill] = {}
        self._loaded: set[str] = set()  # deduplicate activations
        self._discover()

    def _discover(self) -> None:
        """Scan skills_path for SKILL.md files and load metadata."""
        if not self._path.exists():
            return

        for skill_md in self._path.rglob("SKILL.md"):
            skill = _parse_skill_md(skill_md)
            if skill:
                self._skills[skill.name] = skill
            else:
                logger.warning("skill_parse_failed", path=str(skill_md))

    def get_catalog_prompt(self) -> str:
        """Return skill catalog for injection into system prompt (Tier 1).

        Only name + description — ~100 tokens per skill.
        Returns empty string if no skills found.
        """
        if not self._skills:
            return ""

        lines = ["<available_skills>"]
        for skill in self._skills.values():
            lines.append(f"  <skill>")
            lines.append(f"    <name>{skill.name}</name>")
            lines.append(f"    <description>{skill.description}</description>")
            lines.append(f"  </skill>")
        lines.append("</available_skills>")
        lines.append(
            "\nWhen a task matches a skill's description, "
            "call load_skill(name) to get full instructions."
        )
        return "\n".join(lines)

    def load(self, name: str) -> str:
        """Load full skill instructions on demand (Tier 2).

        Returns body content (frontmatter stripped).
        Deduplicates — returns note if already loaded this session.
        """
        if name not in self._skills:
            available = ", ".join(self._skills.keys())
            return f"Skill '{name}' not found. Available: {available}"

        if name in self._loaded:
            return f"Skill '{name}' already loaded in this session."

        self._loaded.add(name)
        skill = self._skills[name]
        return f"<skill_content name=\"{name}\">\n{skill._body}\n</skill_content>"

    def as_tool(self):
        """Return a LangChain @tool for the LLM to call."""
        from langchain_core.tools import tool
        manager = self

        @tool
        def load_skill(name: str) -> str:
            """Load full instructions for a skill by name.
            Call this when a task matches a skill's description in the available_skills catalog."""
            return manager.load(name)

        return load_skill

    @property
    def skill_count(self) -> int:
        return len(self._skills)

    @classmethod
    def from_settings(cls) -> SkillManager:
        """Create from app settings."""
        try:
            from agent.config import Settings
            settings = Settings(_env_file=None, _cli_parse_args=False)
            return cls(settings.skills.path)
        except Exception:
            return cls("skills")
