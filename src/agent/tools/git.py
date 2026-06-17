"""Git CLI tools for code review.

Tools: git_diff, git_changed_files, git_show_file, git_log (all READ).
Uses local git CLI — works with any provider (GitHub, GitLab, Bitbucket).
"""

from __future__ import annotations

import subprocess

from langchain_core.tools import tool

from agent.tools.base import ToolPermission, ToolRegistry


def _run_git(args: list[str], cwd: str = ".") -> str:
    """Run a git command and return stdout. Returns error message on failure."""
    try:
        result = subprocess.run(
            ["git"] + args,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            return f"Error: {result.stderr.strip()}"
        return result.stdout.strip()
    except FileNotFoundError:
        return "Error: git is not installed"
    except subprocess.TimeoutExpired:
        return "Error: git command timed out"


@tool
def parse_mr_url(url: str) -> str:
    """Parse a merge/pull request URL to extract provider, repo, and MR/PR number.

    Supports GitHub, GitLab, and Bitbucket URLs.
    Returns structured info: provider, repo, pr_number, clone_url.
    """
    import re

    # GitHub: https://github.com/owner/repo/pull/123[/anything]
    m = re.match(r"https?://github\.com/([^/]+/[^/]+)/pull/(\d+)", url)
    if m:
        repo, pr = m.group(1), m.group(2)
        # Extract commit SHA if present in /changes/<sha> or /commits/<sha>
        sha_match = re.search(r"/(?:changes|commits)/([0-9a-f]+)", url)
        sha_line = f"\ncommit_sha={sha_match.group(1)}" if sha_match else ""
        return f"provider=github\nrepo={repo}\npr_number={pr}\nclone_url=https://github.com/{repo}.git{sha_line}"

    # GitLab: https://gitlab.com/owner/repo/-/merge_requests/123
    m = re.match(r"https?://([^/]+)/(.+?)/-/merge_requests/(\d+)", url)
    if m:
        host, repo, mr = m.group(1), m.group(2), m.group(3)
        return f"provider=gitlab\nhost={host}\nrepo={repo}\nmr_number={mr}\nclone_url=https://{host}/{repo}.git"

    # Bitbucket: https://bitbucket.org/workspace/repo/pull-requests/123
    m = re.match(r"https?://bitbucket\.org/([^/]+/[^/]+)/pull-requests/(\d+)", url)
    if m:
        repo, pr = m.group(1), m.group(2)
        return f"provider=bitbucket\nrepo={repo}\npr_number={pr}\nclone_url=https://bitbucket.org/{repo}.git"

    return f"Error: Could not parse URL '{url}'. Supported: GitHub, GitLab, Bitbucket PR/MR URLs."


@tool
def git_clone_and_checkout(clone_url: str, branch: str = "", pr_number: str = "", target_dir: str = "/tmp/review") -> str:
    """Clone a repo and checkout the specified branch or PR for review.

    For fork PRs, use pr_number instead of branch — fetches refs/pull/<N>/head.
    Returns the local directory path where the repo was cloned.
    """
    import shutil
    from pathlib import Path

    work_dir = Path(target_dir) / clone_url.split("/")[-1].replace(".git", "")

    # Clean previous clone
    if work_dir.exists():
        shutil.rmtree(work_dir)

    # Clone (no branch yet if using PR ref)
    args = ["clone", "--depth", "50"]
    if branch and not pr_number:
        args += ["--branch", branch]
    args += [clone_url, str(work_dir)]

    result = _run_git(args, cwd="/tmp")
    if result.startswith("Error"):
        return result

    # If PR number provided, fetch the PR ref (works for forks)
    if pr_number:
        fetch_result = _run_git(
            ["fetch", "origin", f"pull/{pr_number}/head:pr-{pr_number}"],
            cwd=str(work_dir),
        )
        if fetch_result.startswith("Error"):
            return f"Error fetching PR #{pr_number}: {fetch_result}"
        _run_git(["checkout", f"pr-{pr_number}"], cwd=str(work_dir))
        branch = f"pr-{pr_number}"

    # Fetch the default branch for comparison
    if branch:
        _run_git(["fetch", "origin", "main:main"], cwd=str(work_dir))
        _run_git(["fetch", "origin", "master:master"], cwd=str(work_dir))

    return f"Cloned to {work_dir}\nbranch={branch or 'default'}\ncwd={work_dir}"


@tool
def git_diff(ref: str = "HEAD~1", path: str = "", cwd: str = ".") -> str:
    """Get the diff of changes. Use ref='main..HEAD' for branch comparison, ref='HEAD~1' for last commit, or a commit SHA."""
    args = ["diff", ref]
    if path:
        args += ["--", path]
    output = _run_git(args, cwd=cwd)
    return output[:8000] if output else "No changes found."


@tool
def git_changed_files(ref: str = "HEAD~1", cwd: str = ".") -> str:
    """List files changed in a ref range. Use ref='main..HEAD' for branch comparison. Returns filename and change status (A/M/D)."""
    output = _run_git(["diff", "--name-status", ref], cwd=cwd)
    return output or "No changed files."


@tool
def git_default_branch(cwd: str = ".") -> str:
    """Detect the default branch name (main or master)."""
    # Try remote HEAD
    result = _run_git(["symbolic-ref", "refs/remotes/origin/HEAD", "--short"], cwd=cwd)
    if not result.startswith("Error"):
        return result.replace("origin/", "")
    # Fallback: check if main or master exists
    for branch in ["main", "master"]:
        check = _run_git(["rev-parse", "--verify", branch], cwd=cwd)
        if not check.startswith("Error"):
            return branch
    return "main"


@tool
def git_branch_diff(branch: str = "", base: str = "", cwd: str = ".") -> str:
    """Get diff between current/specified branch and base branch. Auto-detects default branch if base not specified."""
    if not base:
        base = git_default_branch.invoke({"cwd": cwd})
    if not branch:
        branch = "HEAD"
    ref = f"{base}...{branch}"
    output = _run_git(["diff", ref], cwd=cwd)
    return output[:8000] if output else f"No changes between {base} and {branch}."


@tool
def git_branch_files(branch: str = "", base: str = "", cwd: str = ".") -> str:
    """List files changed between current/specified branch and base branch. Auto-detects default branch if base not specified."""
    if not base:
        base = git_default_branch.invoke({"cwd": cwd})
    if not branch:
        branch = "HEAD"
    ref = f"{base}...{branch}"
    output = _run_git(["diff", "--name-status", ref], cwd=cwd)
    return output or f"No changed files between {base} and {branch}."


@tool
def git_show_file(path: str, ref: str = "HEAD", cwd: str = ".") -> str:
    """Show full content of a file at a specific ref (commit/branch). Useful for understanding context around changes."""
    output = _run_git(["show", f"{ref}:{path}"], cwd=cwd)
    return output[:10000] if output else f"File '{path}' not found at {ref}."


@tool
def git_log(n: int = 10, path: str = "", cwd: str = ".") -> str:
    """Show recent commit history. Optionally filter by file path."""
    args = ["log", f"-{n}", "--oneline", "--no-decorate"]
    if path:
        args += ["--", path]
    return _run_git(args, cwd=cwd)


def register_git_tools(registry: ToolRegistry) -> None:
    """Register all git tools with READ permission."""
    registry.register("parse_mr_url", ToolPermission.READ, parse_mr_url)
    registry.register("git_clone_and_checkout", ToolPermission.READ, git_clone_and_checkout)
    registry.register("git_diff", ToolPermission.READ, git_diff)
    registry.register("git_changed_files", ToolPermission.READ, git_changed_files)
    registry.register("git_default_branch", ToolPermission.READ, git_default_branch)
    registry.register("git_branch_diff", ToolPermission.READ, git_branch_diff)
    registry.register("git_branch_files", ToolPermission.READ, git_branch_files)
    registry.register("git_show_file", ToolPermission.READ, git_show_file)
    registry.register("git_log", ToolPermission.READ, git_log)
