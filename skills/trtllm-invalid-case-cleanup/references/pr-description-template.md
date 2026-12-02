# Draft PR Description Template

Title: `[None][test] <what was cleaned and why>`

Replace `None` with a JIRA or NVBug id when one exists. Open the PR as a **draft** (`gh pr create --draft`). Fill every section; write `none` rather than deleting a section.

```markdown
## Summary

<Two or three sentences summarizing the full-repo L0 `test-db` validity audit (`l0_*.yml`), how many invalid entries/tests were cleaned up under Condition 1 (entirely skipped) and Condition 2 (claim mismatch / undocumented escape or fallback), and the commit/HEAD inspected.>

## How the cases were found

- **Scope:** Full scan of all `tests/integration/test_lists/test-db/l0_*.yml` entries resolved against `jenkins/L0_Test.groovy`, `tests/integration/test_lists/waives.txt`, test code, and product source.
- **Condition 1 (Not entirely skipped):** Verified whether at least 1 subtest per entry executes on at least 1 matching live stage (`--unittest-markexpr`, `--run-ray`, markers, fixtures, waives, CTest/GTest wrappers, perf sanity).
- **Condition 2 (Exact claim, no undocumented escape/fallback):** Traced claims (node id, params, docstrings, comments) through test bodies and source selectors/validators to confirm the claimed path runs without silent bypass or fallback.
- **Ownership:** Resolved via `.github/CODEOWNERS` (last match wins across test and source paths) and `git log` / `git blame`.

## Decisions

| # | Entry or test | Criterion | Owner | Why it is invalid (evidence) | Change | Coverage afterwards |
|---|---|---|---|---|---|---|
| 1 | `<node id or list entry>` | C1 / C2 | `@NVIDIA/trt-llm-...` (`<last commit/author>`) | `<what the test claims or schedule expects> vs <what happens>`, `path/to/file.py:<line>` | removed from `l0_x.yml` / moved to `l0_y.yml` / fixed / unlisted with NOTE / skip changed to fail | still runs on `<stage>` via `<test>`; or **lost** |

## Tracked full-entry waives (unchanged)

- `<entry>`: waived by `<waives.txt line>` (`<tracking bug>`), owner `@NVIDIA/...` — left registered per `tests/integration/test_lists/AGENTS.md`.

## Unchanged on purpose / Unresolved

- `<entry>`: <why it passed C1/C2 (for example documented fallback test), or why it stays unresolved without target hardware>.

## Test placement

<One sentence per moved or retained entry explaining which live stage runs it now and why frequency/cost match `tests/AGENTS.md`, or `none`.>

## Validation

- [ ] `python3 scripts/check_test_list.py --validate --check-duplicate-waives`
- [ ] `python3 scripts/check_test_list.py --l0 --waive`
- [ ] `pytest --collect-only -q` on every touched test file (unlisted ids still collect)
- [ ] `pre-commit run --files <changed files>`
- Not run locally: <check and reason, or "none">

## Restoring an unlisted test

For each test kept in the tree with a `# NOTE:`: the change required before restoring it to an L0 list (or `none`).
```

Writing rules:

- Open as a draft PR (`gh pr create --draft`).
- One row per decision (shared root causes may share an evidence cell); cite exact `file:line`.
- Always include the owning team from `.github/CODEOWNERS` and author/commit reference (no raw email addresses).
- State remaining coverage explicitly (`<stage>` + `<test>`, or **lost**); a smaller list alone does not prove equal coverage.
