# DSPy Integration — Sprint 4: Optimization + Production Hardening

## Sprint Goal
BootstrapFewShot compiling; Refine working; save/load persists across restarts.

---

## US-012: BootstrapFewShot

**T-012.1: Add BootstrapFewShot optimizer**
- File: `src/agent/providers/dspy/optimizer_factory.py`
- Config: `max_bootstrapped_demos`, `max_labeled_demos`
- Verify:
  - Unit: optimizer runs on 10-example trainset without error
  - E2E: Compiled module scores higher than uncompiled on eval set

---

## US-013: Refine

**T-013.1: Add Refine module wrapper**
- File: `src/agent/providers/dspy/module_factory.py`
- `"refine"` wraps any module with N retry iterations using metric as reward
- Verify:
  - Unit: Refine with N=3 calls underlying module up to 3 times
  - E2E: Low-quality answer gets improved after refinement

---

## US-014: Save / Load

**T-014.1: Implement save/load in module lifecycle**
- File: `src/agent/providers/dspy/module_factory.py`
- `save(module, path)` and `load(path)` → persisted JSON
- Auto-load at startup if `save_path` exists
- Verify:
  - Unit: save → load round-trip produces same predictions
  - E2E: Optimize → save → restart app → loads compiled module (check log "loaded compiled")

**T-014.2: Add CLI commands**
- `uv run agent dspy save --module <name>`
- `uv run agent dspy load --module <name>`
- Verify: E2E: save + load cycle via CLI

---

## E2E Verification: `scripts/verify_sprint4.py`
```
1. Bootstrap on trainset → save compiled module
2. Load compiled module → evaluate → score >= baseline + 10%
3. Refine module produces better output than single-shot
```
