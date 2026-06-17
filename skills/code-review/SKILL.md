---
name: code-review
description: Reviews source code changes for correctness, security, performance, style, and architecture issues. Use when reviewing PRs, MRs, or commits.
---

# Code Review Skill

## When to Use
When reviewing source code changes (commits, PRs, MRs) for quality, security, and correctness.

## Review Checklist

### 1. Correctness
- Does the code do what it claims?
- Are edge cases handled (null, empty, overflow, concurrent access)?
- Are error paths handled (try/catch, error returns, timeouts)?
- Do types match (especially at boundaries: API calls, DB queries, file I/O)?
- Are assumptions documented or validated?

### 2. Security
- Input validation: is all external input sanitized?
- SQL injection: are queries parameterized?
- Auth/authz: are permissions checked before sensitive operations?
- Secrets: are credentials, tokens, keys hardcoded or logged?
- SSRF/XSS: can user input reach network calls or HTML output?
- Dependencies: are new deps from trusted sources with pinned versions?

### 3. Performance
- N+1 queries: loops that make DB/API calls per iteration?
- Memory: large objects loaded fully when streaming would work?
- Complexity: O(n²) algorithms where O(n) or O(n log n) is possible?
- Caching: repeated expensive computations that could be cached?
- Indexes: new queries that need DB indexes?

### 4. Style/Conventions
- Naming: do names describe intent (not implementation)?
- DRY: is logic duplicated that should be extracted?
- Dead code: unused imports, unreachable branches, commented-out code?
- Formatting: consistent with project style (indentation, line length)?
- Documentation: are public APIs and complex logic documented?

### 5. Architecture
- Single Responsibility: does each function/class do one thing?
- Coupling: does the change introduce tight coupling between modules?
- Abstraction level: is the right layer handling this logic?
- Testability: can the new code be unit tested in isolation?
- API design: is the interface intuitive and consistent?

## Output Format

For each file:
```
## path/to/file.py
- **Correctness**: [findings]
- **Security**: [findings]
- **Performance**: [findings]
- **Style**: [findings]
- **Architecture**: [findings]
```

Overall verdict: `APPROVE` | `REQUEST_CHANGES` | `COMMENT`

## Severity Levels
- 🔴 **Critical** — must fix before merge (bugs, security vulnerabilities)
- 🟡 **Warning** — should fix, not a blocker (performance, style)
- 🟢 **Suggestion** — nice to have (refactoring, naming)
