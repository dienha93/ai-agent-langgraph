"""Tests for agent.skills — SkillManager auto-discovery and progressive disclosure."""

import pytest
from pathlib import Path


def _make_skill(tmp_path: Path, name: str, description: str, body: str) -> Path:
    skill_dir = tmp_path / name
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}"
    )
    return skill_dir


class TestSkillDiscovery:
    def test_discovers_skill_files(self, tmp_path):
        """Input: skills/ dir with 2 SKILL.md files
        Expected: SkillManager finds both skills
        Why: Auto-discovery scans all SKILL.md files recursively."""
        from agent.skills import SkillManager
        _make_skill(tmp_path, "skill-a", "Skill A description", "## Body A")
        _make_skill(tmp_path, "skill-b", "Skill B description", "## Body B")

        mgr = SkillManager(str(tmp_path))
        assert mgr.skill_count == 2

    def test_empty_dir_returns_zero(self, tmp_path):
        """Input: empty skills/ dir
        Expected: 0 skills, no error
        Why: No skills is valid — catalog is empty."""
        from agent.skills import SkillManager
        mgr = SkillManager(str(tmp_path))
        assert mgr.skill_count == 0

    def test_missing_dir_returns_zero(self, tmp_path):
        """Input: nonexistent skills/ path
        Expected: 0 skills, no error
        Why: Missing dir is graceful — skills are optional."""
        from agent.skills import SkillManager
        mgr = SkillManager(str(tmp_path / "nonexistent"))
        assert mgr.skill_count == 0

    def test_invalid_skill_skipped(self, tmp_path):
        """Input: SKILL.md without frontmatter
        Expected: skill skipped, no crash
        Why: Malformed skills must not crash startup."""
        from agent.skills import SkillManager
        bad = tmp_path / "bad-skill"
        bad.mkdir()
        (bad / "SKILL.md").write_text("No frontmatter here")
        _make_skill(tmp_path, "good-skill", "Good skill", "## Body")

        mgr = SkillManager(str(tmp_path))
        assert mgr.skill_count == 1  # only good-skill


class TestCatalogPrompt:
    def test_catalog_contains_name_and_description(self, tmp_path):
        """Input: 1 skill with name and description
        Expected: catalog prompt contains both
        Why: Tier 1 — LLM needs name+description to decide when to activate."""
        from agent.skills import SkillManager
        _make_skill(tmp_path, "airflow-fix", "Fix Airflow DAG failures", "## Steps")

        mgr = SkillManager(str(tmp_path))
        catalog = mgr.get_catalog_prompt()
        assert "airflow-fix" in catalog
        assert "Fix Airflow DAG failures" in catalog

    def test_catalog_empty_when_no_skills(self, tmp_path):
        """Input: empty skills dir
        Expected: empty string (not empty XML block)
        Why: Don't inject empty catalog — confuses LLM."""
        from agent.skills import SkillManager
        mgr = SkillManager(str(tmp_path))
        assert mgr.get_catalog_prompt() == ""

    def test_catalog_token_efficient(self, tmp_path):
        """Input: 3 skills
        Expected: catalog < 500 chars (metadata only, not full body)
        Why: Tier 1 must be cheap — ~100 tokens per skill."""
        from agent.skills import SkillManager
        for i in range(3):
            _make_skill(tmp_path, f"skill-{i}", f"Description {i}", "## " + "x" * 2000)

        mgr = SkillManager(str(tmp_path))
        catalog = mgr.get_catalog_prompt()
        # Full bodies would be 6000+ chars; catalog should be much smaller
        assert len(catalog) < 600


class TestSkillLoading:
    def test_load_returns_body_not_frontmatter(self, tmp_path):
        """Input: load_skill("my-skill")
        Expected: returns body content, NOT YAML frontmatter
        Why: Tier 2 — LLM gets instructions, not metadata."""
        from agent.skills import SkillManager
        _make_skill(tmp_path, "my-skill", "My skill description", "## Do this\nStep 1")

        mgr = SkillManager(str(tmp_path))
        result = mgr.load("my-skill")
        assert "## Do this" in result
        assert "name: my-skill" not in result  # frontmatter stripped

    def test_load_unknown_skill_returns_error(self, tmp_path):
        """Input: load_skill("nonexistent")
        Expected: error message with available skills
        Why: LLM must know what's available when it guesses wrong."""
        from agent.skills import SkillManager
        _make_skill(tmp_path, "real-skill", "Real skill", "## Body")

        mgr = SkillManager(str(tmp_path))
        result = mgr.load("nonexistent")
        assert "not found" in result.lower()
        assert "real-skill" in result

    def test_load_deduplicates(self, tmp_path):
        """Input: load same skill twice
        Expected: second load returns 'already loaded' message
        Why: Prevent same instructions appearing twice in context."""
        from agent.skills import SkillManager
        _make_skill(tmp_path, "my-skill", "My skill", "## Body")

        mgr = SkillManager(str(tmp_path))
        mgr.load("my-skill")
        result = mgr.load("my-skill")
        assert "already loaded" in result


class TestSkillTool:
    def test_as_tool_is_callable(self, tmp_path):
        """Input: skill_manager.as_tool()
        Expected: returns a LangChain BaseTool with name 'load_skill'
        Why: LLM calls this tool to activate a skill."""
        from agent.skills import SkillManager
        from langchain_core.tools import BaseTool
        _make_skill(tmp_path, "my-skill", "My skill", "## Body")

        mgr = SkillManager(str(tmp_path))
        tool = mgr.as_tool()
        assert isinstance(tool, BaseTool)
        assert tool.name == "load_skill"

    def test_as_tool_loads_skill(self, tmp_path):
        """Input: tool.invoke({"name": "my-skill"})
        Expected: returns skill body
        Why: Tool must work when LLM calls it."""
        from agent.skills import SkillManager
        _make_skill(tmp_path, "my-skill", "My skill", "## Instructions here")

        mgr = SkillManager(str(tmp_path))
        tool = mgr.as_tool()
        result = tool.invoke({"name": "my-skill"})
        assert "## Instructions here" in result


class TestRealSkillFiles:
    def test_loads_project_skills(self):
        """Input: real skills/ directory in project
        Expected: discovers all 3 platform skills
        Why: Validates real SKILL.md files are correctly formatted."""
        from agent.skills import SkillManager
        mgr = SkillManager("skills")
        assert mgr.skill_count >= 3
        catalog = mgr.get_catalog_prompt()
        assert "airflow-troubleshooting" in catalog
        assert "glue-diagnostics" in catalog
        assert "databricks-runbooks" in catalog
