# omegaprompt — Easy Start

> Includes the 2.2.2 engine initialization before MCP transport; the internal cold-import cause remains UNKNOWN.

> **2.2.1 (2026-10-28): neutral parameters respect configured subsets.** Select STANDARD/MEDIUM by their positions in the allowed lists, falling back to the first allowed value. Public 2.2.0 unintentionally used DEEP for the default baseline and rejected valid singleton lists. Fresh baseline scores, costs and selections can change; historical artifacts are preserved. [Reproduction and migration](docs/release/2.2.1.md).

Raw optimizer integers are indices into the configured `MetaAxisSpace` lists, not the global `REASONING_ORDINALS`/`OUTPUT_BUDGET_ORDINALS` helper mappings.

> **2.2.0 (2026-10-28): evaluation integrity and bounded work.** Context changes invalidate memoized observations. `PromptTarget.evaluate(..., use_cache=False)` performs fresh calls; cache replay adds no independent observation. Parallel evaluation retains at most `max_workers` submitted results and preserves input order. Failed target/judge attempts and returned usage remain in target accounting; no partial success is cached. Explicit disjoint mode rejects overlapping IDs. [Evidence and migration](docs/release/2.2.0.md).


> The short version, for people who found the full README intimidating.

[![PyPI](https://img.shields.io/pypi/v/omegaprompt?color=blue&label=pypi&cacheSeconds=3600)](https://pypi.org/project/omegaprompt/)

Full doc: [README.md](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md) · 한국어 Easy: [EASY_README_KR.md](https://github.com/hibou04-ops/omegaprompt/blob/main/EASY_README_KR.md) · 한국어 Full: [README_KR.md](https://github.com/hibou04-ops/omegaprompt/blob/main/README.ko.md)

---

## v2.3.0 — Should I switch to the new answer?

Imagine that two answers changed, and the new version appears correct both times. If one pair was marked backwards, one win becomes a loss. The apparent improvement disappears. The new Python comparison tools can tell you when to pause before spending money on another round of grading.

With 2.3.0 installed, run this from the source directory. Everything in the [example](https://github.com/hibou04-ops/omegaprompt/blob/main/examples/evidence_comparison.py) is synthetic and local.

```bash
python examples/evidence_comparison.py
```

- **`SWITCH`** means the proposed change met the selected rule on these cases. In the example, three wins can withstand one reversal.
- **`DEFER`** means there is no usable decision. Two wins could cancel, so the extra judges are not called. The example rechecks the answers against a fixed arithmetic key.
- **`KEEP`** retains the baseline when the saved scores show no meaningful improvement. **`BLOCK`** stops a candidate that failed a hard gate.

### Pick a comparison

| What you want to know | Where to start |
|---|---|
| Do the stored scores match the answers' grades? | `replay_scores` checks one record. `compare_saved` compares a pinned pair without new calls. |
| Would both graders agree? | `compare_crossed` requires exact grades. `compare_margin` asks whether each grader sees enough improvement. |
| Are more answers correct? | `bind_anchors` and `compare_anchored` use exhaustive keys. `bind_verdicts` and `compare_verified` use checks of observed answers. Both also require the score margin. |
| Could correctness outweigh style? | `bind_objective` declares which scores may drop. `compare_objective` protects the rest and every hard gate, even when reconsidering `KEEP`. |
| Is the evidence ambiguous? | `recheck_step` plans exact independent checks after `truth_unknown`. `bind_intersection` and `compare_intersection` use two complete tables, each with at most one wrong changed row. |

Try this without a dataset file. Each pair gives the old and new correctness flags. The bounds count net wins.

```python
from omegaprompt.core.judge_verdicts import verdict_bounds

win = (False, True)
assert verdict_bounds([win, win], max_bad_rows=1) == (0, 2)
assert verdict_bounds([win, win, win], max_bad_rows=1) == (1, 3)
```

**Before collecting answers**, choose the rule, permitted errors and minimum gain. Capture each arm's test settings with `capture_context` for a supported `PromptTarget` and `LLMJudge`. Save the original JSON and keep each `bind_evaluation` pin separately. A pin checks whether the record changed. It cannot tell whether two graders copied the same wrong key. If the sources, error limit or original records are uncertain, stop.

Include unchanged items in the denominator. For `D` changed answers, reserve `max_scores` of at least `2 * D` per rescore. `extra_scores` counts attempts, including failures. Early stopping can save calls on a losing case. A late failure can still use the full budget. Remote judges may receive your inputs and answers and incur charges. Confirm permission first.

**Moving from 2.2.8** requires no change to normal calibration, CLI, MCP or artifact files. Comparisons are opt-in. Use actual booleans for gate results, a plain `dict` for intersection context and fresh evaluations when the original pins are missing. Never substitute a favorable comparison for a failed check. See the [Python guide](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#64-comparing-saved-evaluations) and [release notes](https://github.com/hibou04-ops/omegaprompt/blob/main/docs/release/releases/v2.3.0.md).

<a id="v228--measured-noise-preflight"></a>
### Measured-noise preflight

The offline `omegaprompt.runtime.verify_calibration_preflight()` hook defaults
`noise_floor_mde` to `None`. Omitting it or passing `None` yields
`verdict="NOT_ESTABLISHED"`, `preflight_status="PREFLIGHT_UNMEASURED_NOISE"`, and
`noise_floor_measured=False`. An explicit zero has `noise_floor_measured=True`
but is rejected. Only a supplied finite positive noise floor, a finite
`observed_delta > noise_floor_mde`, and no blocking traps yield
`PREFLIGHT_VALIDATED`; other valid inputs yield `PREFLIGHT_REJECTED`. Negative
noise, nonfinite numbers, and booleans are input errors.

`noise_floor_measured=True` records the caller's supplied-measurement assumption;
the value alone cannot prove measurement provenance, independence, or statistical
power. Every result keeps `holdout_verified=False` and
`deployment_authorized=False`. This helper performs no calibration or independent
holdout experiment, and a local pass establishes neither generalization nor
deployment approval.

This source tree targets version `2.3.0`. Publication is a separate step.
Check [PyPI](https://pypi.org/project/omegaprompt/) and the
[publish workflow results](https://github.com/hibou04-ops/omegaprompt/actions/workflows/publish.yml)
for public availability and build provenance. The version number alone is not a
publication receipt. The commands below install checked-out source. The default
GitHub Action likewise installs its bundled source.

```python
from omegaprompt.runtime import verify_calibration_preflight

assert verify_calibration_preflight(0.2)["preflight_status"] == "PREFLIGHT_UNMEASURED_NOISE"
assert verify_calibration_preflight(0.2, 0.0)["verdict"] == "NOT_ESTABLISHED"
result = verify_calibration_preflight(0.2, 0.1)
assert result["verdict"] == "PREFLIGHT_VALIDATED"
assert result["preflight_status"] == "PREFLIGHT_VALIDATED"
assert result["noise_floor_measured"] is True
assert result["holdout_verified"] is False
assert result["deployment_authorized"] is False
```

The optional server supports `mcp>=1.0.0,<2.0.0`.

## Start here · Standalone use · Integration/Docking

**Use a checked-out source tree for the example files.**

Calibrate prompt configurations through omega-lock and inspect CalibrationArtifact JSON against declared ship gates.

Use Python 3.11 or 3.12. Cloning and installing dependencies requires network access.

```bash
git clone https://github.com/hibou04-ops/omegaprompt.git
cd omegaprompt
python -m pip install .
omegaprompt --help
omegaprompt check-artifact examples/reference/reference_artifact.json
omegaprompt report examples/reference/reference_artifact.json --format json
```

The integrity check and report run offline without API keys. The stored artifact is synthetic. Live calibration requires configured providers and may incur costs.

`omega-lock>=0.3.12,<0.4.0` is installed automatically. The two optional mini packages produce preflight data for `derive_adaptation_plan`. Convert external datasets, variants or rules to omegaprompt types before use.

[Docking contracts and runnable data handoff](https://github.com/hibou04-ops/omega-lock/blob/main/DOCKING.md) · [Full guide](README.md).

MCP: install the distribution with `[mcp]` and use its existing server executable. FastMCP support is bounded to MCP SDK `>=1.0.0,<2.0.0`; tool names are retained; classify_traps gains optional validation inputs.


## The story (60 seconds)

If you choose a prompt because it scores highest on your examples, you have already used those examples for selection. A new set of inputs may expose a failure you missed. Set aside test cases before you tune, and decide what counts as a failure before you see the scores.

---

## What omegaprompt actually does

You hand it three things:

1. **A dataset** — your example inputs (and, ideally, what a good answer looks like).
2. **A rubric** — how to score an answer (rules, or "ask a model to grade it").
3. **A few candidate prompts** — the versions you want to compare.

Supply the training and test files separately. The search uses the training cases. The selected settings are then evaluated on the test cases you provide. Repeating the same cases measures consistency. For an independent check, set aside cases that have never influenced selection.

---

## Install

```bash
pip install omegaprompt
```

---

## Try it right now — no API key, no internet

After installation, run these commands in the source directory to inspect a synthetic artifact and compare two local runs.

```bash
python examples/demo_replay.py
omegaprompt report examples/reference/reference_artifact.json
python examples/evidence_comparison.py
```

Compare the baseline score, the selected training score and the test score. The reference artifact passes its gap check. `MISSING_PER_ITEM_SCORES` means per-item correlation was unmeasured. A small gap alone cannot establish performance on future inputs.

---

## Reading the result

The result is one JSON file. You mostly care about two fields:

- **`.status`** records the run status. Even with `OK`, check which tests actually ran and whether any safeguards were relaxed.
- **`.ship_recommendation`** — a plain-English call: `ship`, `hold`, `experiment`, or `block`.

That's it. If you want the pretty version, `omegaprompt report` turns that JSON into a readable scorecard you can paste into a pull request.

---

## Running it on your own prompt

Prepare your train and disjoint test files, scoring rubric and variants. Configure Anthropic and OpenAI securely first. This example sends data to both providers and can incur charges.

```bash
omegaprompt calibrate train.jsonl \
  --test test.jsonl \
  --validation-mode disjoint \
  --rubric rubric.json \
  --variants variants.json \
  --target-provider anthropic \
  --judge-provider openai \
  --max-gap 0.25 \
  --output artifact.json
```

Read the result with `omegaprompt report artifact.json`. A failed check may still leave a report to inspect.

---

## Two ways to run

- **`guarded`** is the default. It enforces stricter capability and evaluation checks.
- **`expedition`** permits recorded relaxations for exploration. Review those before interpreting the score.

---

## It runs on top of whatever eval you already use

Map your inputs to a dataset, scoring rules to a rubric and candidate settings to variants. Other evaluation tools may need a conversion step. See the [provider matrix](docs/provider-capabilities.md) before picking a grader.

---

## When it's worth it (and when it isn't)

**Worth it** when someone other than you has to trust the prompt — a teammate, ops, compliance, or future-you six months from now — or when you want a prompt change to be reviewable instead of a vibe.

**Overkill** for a one-off throwaway prompt with nobody reviewing it. If you're happy eyeballing ten outputs in a playground, do that — this tool buys you nothing there, and that's fine.

---

Public claims and exact deterministic reference metrics are tracked in the generated [claim ledger](docs/claims/README_CLAIMS.generated.md).

License: Apache 2.0. Copyright (c) 2026 hibou.
