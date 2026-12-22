# TODO

## Enable CI and release automation

Two GitHub Actions workflows are written and ready in `docs/workflows/`, but not
enabled: the GitHub token used for pushes lacks the `workflow` scope, and GitHub
rejects any push that adds a file under `.github/workflows/` from such a token.

- `docs/workflows/ci.yml` — ruff, pytest on Python 3.11–3.14 across Linux, macOS
  and Windows, and an 85% coverage gate, on every push to `main` and every PR.
- `docs/workflows/release.yml` — a pushed `v*` tag re-runs the suite, checks the
  tag matches the declared version, publishes to PyPI via Trusted Publishing
  (OIDC, no token in secrets) and opens a GitHub Release.

To enable them:

1. Re-issue the GitHub token with the `workflow` scope (or push over SSH).
2. `git mv docs/workflows .github/workflows` and commit.
3. Watch the first CI run — **Windows has never executed this test suite.**
4. For releases: on PyPI, add this repository + `release.yml` (environment
   `pypi`) as a trusted publisher for `promptkeep`, then `git push origin vX.Y.Z`.
   Until then, publish by hand: `uv build && uv publish --token ...`.

Until CI exists, run the gate locally before pushing:

```bash
uv run ruff format --check src tests examples && uv run ruff check src tests examples
uv run pytest -q --cov --cov-fail-under=85
```

## The hub and the Claude Code plugin

- Never run yet: the Docker image, the hub and the plugin on Linux, the plugin under WSL.
- Not known: whether the desktop app and other apps built on Claude Code show the plugin's line at
  session start. On a shared login that line is a question, and unanswered sessions wait.
- The plugin installs from `main`; the hub needs a PyPI release for `pip install 'promptkeep[hub]'`.
- Next: a web UI on top of `hub/reader.py`. Later, maybe: Codex.

## Provider adapters

OpenAI `chat.completions` and the Responses API have adapters — which also
covers OpenRouter and every other OpenAI-compatible endpoint. Anthropic and
LiteLLM adapters were considered and are **not planned** (decided 24 Sep 2026).
A third party can still add one: a `ProviderAdapter` subclass registered with
`register_adapter()`, checked by adding a `Scenario` to `tests/test_adapters.py`.

## Strict typing

`mypy --strict src/promptkeep` is clean on the `typing` branch (rebased onto
`main`, never pushed), which also adds mypy to the gate in `docs/workflows/ci.yml`.
Push it, open the PR, merge.

## Before 1.0

- Run `examples/live_smoke.py` against OpenRouter (and OpenAI for the Responses
  chain) — the adapters have never seen a live endpoint.
- Cut the overdue release: PyPI's 0.2.0 records async chat calls empty. The
  local `v0.3.0` tag is stale; 0.4.0 is the honest number.
- The docs site (MkDocs Material); `docs/API.md` is written to drop into it.
- `CONTRIBUTING.md`, `SECURITY.md`, issue templates; the README rewrite.
- Not now, by decision: benchmarks, and the storage backend interface (wait
  until a second backend is real).
