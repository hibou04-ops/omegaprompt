"""Collect comparison inputs before each PromptTarget evaluation.

Use independent deployment revisions when the same addresses can serve
different models. A configuration digest does not attest a remote deployment.
"""

from __future__ import annotations

import hashlib
import json

from omegaprompt.judges import llm_judge
from omegaprompt.providers.base import ProviderCapabilities
from omegaprompt.targets.prompt_target import PromptTarget


def _text(value: object) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError("Expected a non-empty configuration identifier.")
    return value


def _fingerprint(value: object) -> str:
    try:
        payload = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Invalid evaluation configuration.") from None
    return hashlib.sha256(payload).hexdigest()


def _provider(provider, revision: str | None) -> dict:
    # Public declared settings only. Do not inspect SDK clients or environment variables.
    url = getattr(provider, "base_url", None)
    if url is not None:
        _text(url)
    cap = getattr(provider, "capabilities", None)
    reported = None
    if cap is not None:
        caps = cap()
        if not isinstance(caps, ProviderCapabilities):
            raise ValueError("Expected a static provider capability declaration.")
        reported = caps.model_dump(mode="json", exclude={"notes"})
    strict = getattr(provider, "native_strict_schema", None)
    if strict is not None and type(strict) is not bool:
        raise ValueError("Invalid native schema mode.")
    return {
        "name": _text(provider.name),
        "model": _text(provider.model),
        "base_url": url,
        "revision": None if revision is None else _text(revision),
        "native_strict_schema": strict,
        "capabilities": reported,
    }


def capture_context(
    target: PromptTarget,
    protocol: str,
    *,
    split: str,
    target_revision: str | None = None,
    judge_revision: str | None = None,
) -> dict[str, str]:
    """Return a context for bind_evaluation using the current arm's actual setup.

    Pass only adapters with local, static capabilities(). This function never
    calls evaluate or asks the SDK to resolve a deployment. Supply stable,
    non-secret revision identifiers from deployment records when available.
    Never backfill them or reuse the first arm's context on the second arm.
    """
    if type(split) is not str or split != "test":
        raise ValueError("Expected the test split.")
    if type(target) is not PromptTarget or type(target.judge) is not llm_judge.LLMJudge:
        raise ValueError("Expected a PromptTarget with an LLMJudge.")
    judge = target.judge
    return {
        "split": "test",
        "target": _fingerprint(_provider(target.target_provider, target_revision)),
        "judge": _fingerprint(
            [
                _text(judge.name),
                _provider(judge.provider, judge_revision),
                _text(llm_judge.JUDGE_SYSTEM_PROMPT),
                llm_judge.rubric_reasoning_profile().value,
                judge.output_budget.value,
                judge.execution_profile.value,
            ]
        ),
        "protocol": _fingerprint(
            [
                "oa8-capture-2",
                _text(protocol),
                target.execution_profile.value,
                target.space.model_dump(mode="json"),
                target.max_workers,
            ]
        ),
        "variants": _fingerprint(
            target.variants.model_dump(mode="python", warnings="error")
        ),
    }
