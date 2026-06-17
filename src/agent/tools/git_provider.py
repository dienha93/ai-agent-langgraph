"""Abstract git provider interface for posting review comments to PRs.

Concrete implementations (GitHub, GitLab, Bitbucket) will be added later.
This defines the interface so the reviewer agent can call `post_review_comment`
without knowing which provider is used.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ReviewComment:
    """A single review comment on a specific line."""
    path: str
    line: int
    body: str
    category: str  # correctness, security, performance, style, architecture


class GitProvider(ABC):
    """Abstract interface for posting review comments to a PR/MR."""

    @abstractmethod
    def post_review_comment(self, pr_id: str, comment: ReviewComment) -> str:
        """Post a single inline comment on a PR."""
        ...

    @abstractmethod
    def post_review_summary(self, pr_id: str, summary: str, approve: bool = False) -> str:
        """Post overall review summary (approve/request changes)."""
        ...

    @abstractmethod
    def get_pr_info(self, pr_id: str) -> dict:
        """Get PR metadata (title, description, author, base branch)."""
        ...


class GitHubProvider(GitProvider):
    """GitHub PR commenting (future implementation)."""

    def __init__(self, token: str, repo: str):
        self.token = token
        self.repo = repo

    def post_review_comment(self, pr_id: str, comment: ReviewComment) -> str:
        # TODO: implement with GitHub REST API
        return f"[stub] Would post to GitHub {self.repo} PR#{pr_id}: {comment.body[:50]}"

    def post_review_summary(self, pr_id: str, summary: str, approve: bool = False) -> str:
        return f"[stub] Would post review to GitHub {self.repo} PR#{pr_id}"

    def get_pr_info(self, pr_id: str) -> dict:
        return {"provider": "github", "repo": self.repo, "pr_id": pr_id}


class GitLabProvider(GitProvider):
    """GitLab MR commenting (future implementation)."""

    def __init__(self, token: str, project_id: str):
        self.token = token
        self.project_id = project_id

    def post_review_comment(self, pr_id: str, comment: ReviewComment) -> str:
        return f"[stub] Would post to GitLab project {self.project_id} MR!{pr_id}"

    def post_review_summary(self, pr_id: str, summary: str, approve: bool = False) -> str:
        return f"[stub] Would post review to GitLab MR!{pr_id}"

    def get_pr_info(self, pr_id: str) -> dict:
        return {"provider": "gitlab", "project_id": self.project_id, "mr_id": pr_id}


class BitbucketProvider(GitProvider):
    """Bitbucket PR commenting (future implementation)."""

    def __init__(self, token: str, workspace: str, repo: str):
        self.token = token
        self.workspace = workspace
        self.repo = repo

    def post_review_comment(self, pr_id: str, comment: ReviewComment) -> str:
        return f"[stub] Would post to Bitbucket {self.workspace}/{self.repo} PR#{pr_id}"

    def post_review_summary(self, pr_id: str, summary: str, approve: bool = False) -> str:
        return f"[stub] Would post review to Bitbucket PR#{pr_id}"

    def get_pr_info(self, pr_id: str) -> dict:
        return {"provider": "bitbucket", "workspace": self.workspace, "repo": self.repo, "pr_id": pr_id}
