# omegaprompt

**여러 제공자에서 같은 기준으로 프롬프트를 보정합니다.** 학습 데이터로 설정을 고르고 별도의 평가 데이터에서 점수 격차, 필수 게이트, 실행 정책을 확인합니다. 같은 문항의 반복 측정은 일관성을 보여 줍니다. 독립적인 평가에는 선택에 쓰지 않은 문항이 필요합니다.

[![CI](https://github.com/hibou04-ops/omegaprompt/actions/workflows/ci.yml/badge.svg)](https://github.com/hibou04-ops/omegaprompt/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/pypi/l/omegaprompt?color=blue&label=license&cacheSeconds=3600)](LICENSE)
[![Python](https://img.shields.io/pypi/pyversions/omegaprompt?color=blue&cacheSeconds=3600)](https://pypi.org/project/omegaprompt/)
[![PyPI](https://img.shields.io/pypi/v/omegaprompt?color=blue&label=pypi&cacheSeconds=3600)](https://pypi.org/project/omegaprompt/)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)
[![Artifact schema](https://img.shields.io/badge/artifact-schema%20v2.0-blueviolet.svg)](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#8-the-calibrationartifact-schema-v20)
[![MCP](https://img.shields.io/badge/MCP-server-blueviolet.svg)](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#103-mcp-server-claude-code-cursor)
[![Parent framework](https://img.shields.io/badge/framework-omega--lock-blueviolet.svg)](https://github.com/hibou04-ops/omega-lock)

문서: [English](README.md) · **[Easy start](https://github.com/hibou04-ops/omegaprompt/blob/main/EASY_README.md)** · [Full reference](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md) · [한국어](https://github.com/hibou04-ops/omegaprompt/blob/main/README.ko.md) · [쉬운 한국어](https://github.com/hibou04-ops/omegaprompt/blob/main/EASY_README_KR.md) · [Examples gallery](examples/) · [Claim ledger (신뢰 근거)](docs/claims/README_CLAIMS.generated.md)

<!-- QUICKSTART_DEMO_START -->
## 10초 시작: 설치와 오프라인 게이트 결과

```bash
pip install omegaprompt
uvx omegaprompt --help
```

PASS는 입력된 사전검증 조건의 통과만 뜻합니다. 홀드아웃은 미검증이며 배포는 승인되지 않습니다.

설치 후 이 저장소를 복제한 디렉터리에서 아래 데모를 실행합니다. diff 블록은 데모가 출력하는 실제 stdout입니다.

```bash
git clone https://github.com/hibou04-ops/omegaprompt.git
cd omegaprompt
python examples/quickstart_demo.py
```

```diff
- [BLOCKED] unmeasured_noise: PREFLIGHT_UNMEASURED_NOISE; deployment_authorized=False
- [BLOCKED] below_noise: PREFLIGHT_REJECTED; deployment_authorized=False
+ [PASS] preflight_only: PREFLIGHT_VALIDATED; deployment_authorized=False
```
<!-- QUICKSTART_DEMO_END -->


> 이전 2.2.2의 MCP transport 전 engine 초기화 수정을 포함합니다. 내부 cold-import 원인은 UNKNOWN입니다.

> **2.2.1 (2026-10-28): 부분 축의 중립값 교정.** reasoning/budget 중립값은 설정 목록에서 STANDARD/MEDIUM의 위치를 사용하며, 없으면 첫 허용값을 사용합니다. 공개 2.2.0에서 기본 STANDARD가 DEEP으로 해석되거나 유효한 단일값 목록이 실패하던 결함을 교정했습니다. 새 실행의 기준 점수·비용·선택 결과는 달라질 수 있으며 기존 artifact는 보존합니다. [재현과 호환성](docs/release/2.2.1.md).

optimizer의 원시 정수는 설정한 `MetaAxisSpace` 목록의 인덱스입니다. 전역 `REASONING_ORDINALS`/`OUTPUT_BUDGET_ORDINALS` helper 값과 혼동하지 마세요.

> **2.2.0 (2026-10-28): 평가 무결성과 대기 작업 상한.** 데이터·rubric·variants 등 평가 컨텍스트 변경 시 캐시를 무효화합니다. `PromptTarget.evaluate(..., use_cache=False)`는 실제 재측정이며 캐시 재생은 독립 관측으로 세지 않습니다. 병렬 대기 결과는 `max_workers`개 이하이고 입력 순서를 보존합니다. 실패한 target/judge 시도와 반환된 usage도 누적 계측하며 부분 성공은 캐시하지 않습니다. 명시적 disjoint 모드는 ID 중복을 입력 오류로 처리합니다. [검증 근거와 이행 안내](docs/release/2.2.0.md).


키워드: **prompt overfitting · prompt regression testing · LLM eval CI · prompt evaluation · prompt A/B test in CI · held-out validation for prompts · CI ship gate for prompts**

```bash
pip install omegaprompt              # core
pip install "omegaprompt[mcp]"       # + MCP server (Claude Code / Cursor)
```


<!-- public-claim-ledger:start -->
> Claim evidence source: [docs/claims/public_claim_ledger.json](docs/claims/public_claim_ledger.json), rendered by `python tools/generate_readme_claims.py`.
<!-- public-claim-ledger:end -->

신뢰 문서: [trust model](docs/trust-model.md) · [toolkit positioning](docs/toolkit-positioning.md) · [provider capabilities](docs/provider-capabilities.md) · [profiles and risk boundaries](docs/profiles-and-risk-boundaries.md) · [release checklist](docs/release/release-checklist.md) · [post-release verification](docs/release/release-checklist.md#post-release-network-verification).

---

## v2.3.0 — 저장된 두 응답을 비교하는 법

후보의 평균 점수가 높아져도 실제 정답 수가 늘었는지는 불확실할 수 있습니다. 2.3.0에서는 두 평가 기록을 보관해 오프라인으로 점수를 대조하고, 후보를 채택하기 전에 어떤 증거를 더 요구할지 정할 수 있습니다. Python에서 선택해 호출하는 기능이며 기존 보정 절차와 산출물 게이트는 그대로입니다.

[비교 방법 선택표](#64-저장된-평가-비교) · [오프라인 예제](https://github.com/hibou04-ops/omegaprompt/blob/main/examples/evidence_comparison.py) · [릴리스 노트와 이행 안내](https://github.com/hibou04-ops/omegaprompt/blob/main/docs/release/releases/v2.3.0.md)

패키지 설치 후 2.3.0 소스 루트에서 실행하세요. 합성 데이터만 사용하며 키나 네트워크 연결이 필요 없습니다.

```bash
python examples/evidence_comparison.py
```

세 행에서 이겼다면 한 승리가 패배로 뒤집혀도 한 승리가 남습니다. 두 행에서 이겼다면 동점이 될 수 있습니다. 예제는 두 번째 경우 추가 채점 전에 `DEFER`가 나오는 이유, 정확한 재검사 절차, 응답이 같아 `KEEP`이 되는 경우를 보여 줍니다.

<a id="v228--측정-노이즈-사전검사"></a>
### 측정 노이즈 사전검사

오프라인 `omegaprompt.runtime.verify_calibration_preflight()`의
`noise_floor_mde` 기본값은 `None`입니다. 생략하거나 `None`을 전달하면
`verdict="NOT_ESTABLISHED"`, `preflight_status="PREFLIGHT_UNMEASURED_NOISE"`,
`noise_floor_measured=False`로 차단합니다. 명시적 0은
`noise_floor_measured=True`지만 검증을 거부합니다. 유한한 양수 노이즈와 유한한
`observed_delta > noise_floor_mde`가 주어지고 blocking trap이 없을 때만
`PREFLIGHT_VALIDATED`입니다. 나머지 유효 입력은 `PREFLIGHT_REJECTED`이며,
음수 노이즈·비유한 수·boolean은 입력 오류입니다.

`noise_floor_measured=True`는 호출자가 측정값을 제공했다는 가정을 기록합니다.
숫자만으로 측정 출처·독립성·통계적 power를 입증하지 않습니다. 모든 결과는
`holdout_verified=False`, `deployment_authorized=False`입니다. 이 helper는
calibration이나 독립 holdout 실험을 수행하지 않으며 로컬 통과는 일반화 성립이나
배포 승인이 아닙니다.

이 소스의 목표 버전은 `2.3.0`입니다. 패키지 게시 여부는 별도로 확인하세요.
[PyPI](https://pypi.org/project/omegaprompt/)와
[publish workflow 결과](https://github.com/hibou04-ops/omegaprompt/actions/workflows/publish.yml)에서
공개 여부와 빌드 출처를 확인하세요. 버전 표기만으로 게시 완료를 입증하지 않습니다.
아래 명령은 체크아웃한 소스를 설치하며 기본 GitHub Action도 해당 Action에 동봉된 소스를 설치합니다.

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

선택 사항인 MCP 서버는 `mcp>=1.0.0,<2.0.0`을 사용합니다. 가져오기 경로 호환 코드만으로 SDK 2.x 지원을 보장하지 않습니다.

## 시작 · 단독 사용 · 도킹

**저장소에 있는 예제로 시작한 뒤 자신의 평가 문항을 준비하세요.**

omega-lock 엔진으로 프롬프트 설정을 보정하고 CalibrationArtifact의 선언된 배포 기준을 검사합니다.

Python 3.11 또는 3.12를 사용하세요. 저장소와 의존성을 내려받을 때는 네트워크가 필요합니다.

```bash
git clone https://github.com/hibou04-ops/omegaprompt.git
cd omegaprompt
python -m pip install .
omegaprompt --help
omegaprompt check-artifact examples/reference/reference_artifact.json
omegaprompt report examples/reference/reference_artifact.json --format json
```

설치 후에는 키 없이 오프라인으로 무결성 검사와 보고서 출력을 할 수 있습니다. 저장된 산출물은 합성 예제입니다. 실제 평가에는 제공자 설정이 필요하며 요금이 발생할 수 있습니다.

`omega-lock>=0.3.12,<0.4.0`은 자동으로 설치됩니다. 선택 사항인 두 mini 패키지는 `derive_adaptation_plan`에 쓸 사전검사 자료를 만듭니다. 다른 도구의 문항·후보·규칙은 먼저 omegaprompt 형식으로 변환하세요.

[실제 연결 방식과 입력·출력](https://github.com/hibou04-ops/omega-lock/blob/main/DOCKING.md) · [전체 안내](README.md).

MCP는 해당 배포명의 `[mcp]` extras와 기존 서버 명령을 사용합니다. 기존 FastMCP 계약은 SDK `>=1.0.0,<2.0.0` 범위로 유지합니다.


<a id="당신의-prompt는-eval-set에-overfit되어-있다--그리고-당신은-그-사실을-모른다"></a>
## 학습 점수만으로 판단하기 어려운 이유

학습 예제에서 앞선 후보가 새로운 입력에서는 뒤처질 수 있습니다. 예제가 적었거나, 입력 구성이 달라졌거나, 채점 기준이 흔들렸을 수 있습니다. 원인을 단정하기 전에 어떤 문항에서 점수가 떨어졌는지 확인하세요.

1. 학습 데이터로 설정을 고릅니다.
2. 별도로 준비한 파일에서 평가합니다. 같은 문항의 반복 측정인지, 선택에 쓰지 않은 문항의 평가인지 미리 정합니다.
3. CI에서 사전에 정한 기준을 검사합니다. 동일한 테스트 문항에서 기존 설정과 후보를 직접 비교하려면 [6.4절](#64-저장된-평가-비교)에 따라 두 평가 기록을 보관하세요.

---

## 이것은 당신의 eval 위에 얹히는 것이지, 그것을 대체하지 않는다

omegaprompt는 프롬프트 보정과 artifact 게이트를 모두 제공합니다. promptfoo·DSPy 등도 자체 평가·검증 기능을 갖추므로 검증 기능이 없다고 단정하지 않습니다. 이 저장소에는 해당 도구의 네이티브 어댑터가 없으며, 사용자가 dataset·prompt variant·내보낸 결과를 Dataset/PromptVariants 또는 RuleJudge 계약으로 변환해야 합니다.


## 30초 데모 — API key 불필요, network 불필요

https://github.com/user-attachments/assets/d4308cc3-b8c1-4bb7-b67d-f763e6c26f11

저장소를 내려받고 설치한 뒤 `demo_replay.py`를 실행하면 기준 산출물을 확인하고 저장된 합성 예제의 출력을 보여 줍니다. 재생에는 키나 네트워크가 필요 없습니다.

```bash
git clone https://github.com/hibou04-ops/omegaprompt.git
cd omegaprompt && pip install -e .

# Replay the deterministic offline calibration (no keys, no network)
PYTHONIOENCODING=utf-8 python examples/demo_replay.py
```

기준 실행의 주요 필드는 다음과 같습니다.

```
status: OK
ship_recommendation: ship

neutral_fitness:    0.4250     # baseline prompt, no tuning
calibrated_fitness: 0.9250     # winner on the TRAIN slice
uplift_percent:     117.65%    # how much tuning helped on TRAIN
test_fitness:       0.9250     # SAME winner on the HELD-OUT slice
generalization_gap: 0.00%      # relative gap on these synthetic cases
kc4_status:         MISSING_PER_ITEM_SCORES
```

기준 예제의 격차 검사는 통과했습니다. `MISSING_PER_ITEM_SCORES`는 문항별 상관이 미측정이라는 뜻입니다. 이 결과만으로 독립적인 일반화 성능을 판단할 수 없습니다.

같은 artifact를 한 줄짜리 CI 판정으로 바꿔보세요:

```bash
omegaprompt gate examples/reference/reference_artifact.json
# exit 0 = gate passed, 1 = blocked, 2 = environment/load error

omegaprompt gate examples/reference/reference_artifact.json --format json   # machine summary for CI
```

ship된 어떤 artifact든, 언제든, 오프라인으로 무결성을 검사하세요:

```bash
omegaprompt check-artifact examples/reference/reference_artifact.json --strict
```

---

## 진짜로 돌려보기 — 당신의 dataset, 당신의 provider

학습용과 평가용 파일을 따로 준비하세요. 아래 예제는 유료 호출을 할 수 있으므로 두 제공자의 인증 정보를 미리 안전하게 설정하세요.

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

보정 전에 기준을 정합니다. 여기서는 `--max-gap`이 상대 점수 격차의 상한입니다. `--min-kc4`는 문항별 점수를 짝지을 수 있을 때 적용됩니다. 서로 겹치지 않는 데이터에는 짝지을 점수가 없습니다. 생성된 `CalibrationArtifact`에서 `status`, `ship_recommendation`과 세부 검사 결과를 확인하세요.

```bash
omegaprompt report artifact.json > report.md            # Markdown (default)
omegaprompt report artifact.json --format html > report.html   # self-contained scorecard, no JS
omegaprompt report artifact.json --format json          # stable, schema-versioned CI summary
```

---

## CI에 끼워넣기 — 빌드를 실패시키는 prompt A/B 테스트

`omegaprompt gate`는 산출물의 무결성과 저장된 게이트 판정을 검사합니다. 통과하면 `0`, 차단하면 `1`, 환경이나 입력 오류에는 `2`를 반환합니다. 아래 Action은 해당 버전 태그가 공개된 뒤 사용하세요.

```yaml
# .github/workflows/prompt-audit.yml
- uses: hibou04-ops/omegaprompt@v2.3.0
  with:
    artifact: artifact.json          # a CalibrationArtifact you produced in a prior step
    format: json                     # machine-readable gate summary
    require-generalization: "true"   # an absent/unverifiable transfer verdict blocks the build
```

raw step이 더 좋으세요? 같은 명령입니다:

```yaml
- run: pip install omegaprompt
- run: |
    omegaprompt calibrate train.jsonl --test test.jsonl \
      --rubric rubric.json --variants variants.json \
      --target-provider anthropic --output new.json
- run: omegaprompt gate new.json --format json    # exit 1 on overfit/unverified — fails the build
- run: omegaprompt diff baseline.json new.json    # exit 1 on regression vs a known-good baseline
```

`gate`는 "*이* artifact가 ship해도 되는가?"에 답하고, `diff`는 "이 PR이 지난번 대비 regression했는가?"에 답합니다. 이제 "방금 system prompt를 손봤어"는 리뷰 가능하고 gate된 변경입니다 — 주사위 던지기가 아닙니다. 완전한 예시 워크플로는 [`examples/ci/ship-gate.yml`](examples/ci/ship-gate.yml)에 있습니다.

---

## 다섯 가지 명령

| 명령 | 하는 일 |
|---|---|
| `omegaprompt calibrate` | train에서 튜닝하고, 이긴 것을 held-out에서 다시 테스트하며, artifact + ship 판정을 씁니다. gate 실패 시 non-zero 종료. |
| `omegaprompt report` | artifact를 Markdown, 단일 파일 HTML scorecard(`--format html`), 또는 안정적인 CI JSON 요약(`--format json`)으로 렌더링합니다. |
| `omegaprompt diff` | 두 artifact 사이의 CI regression gate. **regression 시 non-zero 종료.** deterministic한 machine diff용 `--format json`. |
| `omegaprompt check-artifact` | artifact를 ship 근거로 믿기 전, network 없는 무결성 검사(CI용 `--strict`). |
| `omegaprompt gate` | **CI ship gate**(2.1.0 신규): 무결성 + held-out transfer/격차 판정을 한 명령으로, `0/1/2`로 종료, `--format json`. 실제로 CI에 연결하는 바로 그것. |

함께 설치되는 것: `omegaprompt-mcp`(agent 서버 런처)와 `omegacal`(같은 CLI의 호환 alias).

---

## "내 prompt는 overfit인가?" — 기계가 읽는 단일 숫자

판정과 함께 문항별 상관, 상대 점수 격차를 읽으세요. 실제로 측정할 수 있었던 항목도 확인해야 합니다.

```python
from omegaprompt import extract_overfit_metrics, load_artifact

artifact = load_artifact("examples/reference/reference_artifact.json")
m = extract_overfit_metrics(artifact)
print(m.overfit_verdict)        # GENERALIZES / OVERFIT / UNVERIFIABLE / UNKNOWN
print(m.transfer_correlation)   # per-item r, or None when the split is disjoint
print(m.generalization_gap)     # relative fitness gap
```

기준 산출물은 선언한 게이트를 통과해 `GENERALIZES`로 표시되지만 `transfer_correlation=None`입니다. 실제 일반화 여부를 판단하려면 `transfer_correlation_status`와 데이터 분할을 확인하세요. `omegaprompt report --format json`과 `omegaprompt gate --format json`에서도 같은 요약을 볼 수 있습니다.

---

## 어떻게 동작하는가

당신은 **dataset + judging rubric + 후보 prompt**를 줍니다. 도구는 구조화되고 provider-neutral한 변형 축을 탐색하며 train 슬라이스에서 후보들에 점수를 매깁니다:

| 축 | 무엇을 변화시키는가 |
|---|---|
| System-prompt variant | 당신의 system prompt 중 어느 것 |
| Few-shot count | 예시를 몇 개 포함할지 |
| Reasoning effort | off / light / standard / deep |
| Output budget | small / medium / large 토큰 상한 |
| Response-schema mode | freeform / JSON object / strict schema |
| Tool policy | no tools / optional / required *(선언만 됨; provider에는 아직 연결되지 않음)* |

그런 다음 이긴 구성을 **held-out** 슬라이스에서 다시 테스트하고 사전 선언된 두 개의 gate를 적용합니다:

- **반복 일관성**은 같은 문항의 점수 사이에 계산한 Pearson 상관을 `--min-kc4`와 비교합니다.
- **상대 격차**는 학습과 테스트 점수의 차이를 `--max-gap`과 비교합니다. 겹치지 않는 문항에서는 상관을 측정할 수 없습니다. 격차와 필수 게이트를 확인하세요.

두 기준은 평가 전에 정합니다. 런타임의 walk-forward는 여기서 테스트 데이터 평가를 뜻합니다. 독립적인 평가를 위해서는 선택 과정에 쓰지 않은 문항이 필요합니다.

### 두 가지 모드

- 기본값 **`guarded`**는 지원되지 않는 채점기나 스키마 경로를 거부하고 엄격한 검증 기준을 적용합니다.
- **`expedition`**은 탐색을 위해 일부 조건을 완화하고 내역을 기록합니다. 결과를 사용하기 전에 기능 저하와 위험 표시를 확인하세요.

### Provider와 agent

- [제공자별 기능표](docs/provider-capabilities.md)에서 Anthropic과 OpenAI는 배포 판단용 채점기로 분류합니다. Gemini는 대상 모델로 지원하지만 배포 판단용 채점기로 검증되지 않았습니다. 로컬 백엔드는 실험용입니다. 다른 제공자에게 채점을 맡겨도 같은 오류를 낼 수 있습니다.
- MCP 도구는 `calibrate`, `evaluate`, `report`, `diff`, `measure_sensitivity`, `grade`, `preflight`, `classify_traps`입니다. `gate`는 CLI 또는 Python에서, 저장 응답 비교는 Python에서만 실행합니다.

```bash
pip install "omegaprompt[mcp]"
python -m omegaprompt.mcp           # stdio; Claude Code / Cursor spawn it as a subprocess
```

```json
{ "mcpServers": { "omegaprompt": { "command": "python", "args": ["-m", "omegaprompt.mcp"] } } }
```

---

## 언제 쓰는가

**쓸 가치가 있을 때:** 진짜 train/held-out split이 있다(또는 만들 수 있다); 하류의 누군가가 prompt를 신뢰해야 한다 — ops, compliance, 미래의 당신; 같은 calibration을 다른 vendor에서 replay하고 싶다; prompt PR이 regression 시 CI를 실패시키길 원한다.

**과한 경우:** 일회성 데모 prompt; held-out set이 없고 결과를 검토할 사람도 없다; 출력 10개를 눈으로 봐도 충분하다. 그럴 땐 그냥 playground에서 반복하세요 — 이 도구가 당신에게 주는 것이 없습니다.

**정직한 범위:** offline held-out은 값싼 *스크리닝*이지 production ground truth가 아닙니다. 숫자들은 *당신의 model 위에서 당신의 dataset에 적용한 당신의 rubric*을 반영합니다 — vendor 벤치마크가 아닙니다. safety classifier가 아니며 production A/B 텔레메트리의 대체물도 아닙니다. [제한 사항](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#14-limitations-and-scope-boundaries)을 참고하세요.

---

## 내부 구조

```python
# calibrate / report / diff / check-artifact / gate are the omegaprompt CLI commands.
# run_p1 / P1Config come from the underlying omega-lock calibration engine:
from omega_lock import run_p1, P1Config   # run_p1 = the engine's core calibration run; the CLI wraps it
```

calibration 엔진은 [`omega-lock`](https://github.com/hibou04-ops/omega-lock)으로, 이 prompt adapter가 재사용하는 일반 ML parameter-calibration 커널입니다. `omegaprompt`는 그것을 held-out gate, 세 judge(`RuleJudge` / `LLMJudge` / `EnsembleJudge`), provider-neutral 축, `CalibrationArtifact` schema(v2.0), CI `diff`, 그리고 새 `gate` ship 판정으로 감싼 prompt-calibration CLI이자 PyPI 배포판입니다.

*omega*라는 이름은 최종 ship 검사 — prompt가 나가기 전에 통과하는 마지막 gate — 입니다. **omegaprompt**라는 이름은 첫 화면에서 당연한 듯 주어지는 게 아니라, 이 페이지의 이 지점에서 비로소 얻어집니다.

> **omegaprompt toolkit의 한 부분** — [omegaprompt](https://github.com/hibou04-ops/omegaprompt) (calibration engine, 본 repo) · [omega-lock](https://github.com/hibou04-ops/omega-lock) (audit framework) · [antemortem-cli](https://github.com/hibou04-ops/antemortem-cli) (pre-implementation recon CLI) · [mini-omega-lock](https://github.com/hibou04-ops/mini-omega-lock) (empirical preflight) · [mini-antemortem-cli](https://github.com/hibou04-ops/mini-antemortem-cli) (analytical preflight) · [Antemortem](https://github.com/hibou04-ops/Antemortem) (방법론). Cross-toolkit cookbook(언제 어느 도구를 부를지, agent 시나리오 9개): [AGENT_TRIGGERS.md](AGENT_TRIGGERS.md).

---

## 더 깊이 들어가기

이 README의 나머지는 전체 reference입니다: architecture, `CalibrationArtifact` schema(v2.0), 데이터 계약, 여섯 개의 검색 축 전부, 세 judge, provider adapter 세부, 검증, 그리고 제한 사항. 처음이세요? **[EASY_README.md](https://github.com/hibou04-ops/omegaprompt/blob/main/EASY_README.md)**부터 시작하세요. 실제로 풀어본 작업들(코드 리뷰, 요약, 번역, 디버깅)은 **[`examples/`](examples/)**에서 둘러보세요.

License: Apache 2.0 · Copyright (c) 2026 hibou · PyPI: [omegaprompt](https://pypi.org/project/omegaprompt/) · CLI: `omegaprompt` (alias `omegacal`) · MCP: `omegaprompt-mcp`

---

## 목차

- [30초 데모 (offline, no keys)](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#30-second-demo--no-api-keys-no-network)
- [1. 문제 정의](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#1-problem-statement)
- [2. 기여](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#2-contributions)
- [3. 시스템 architecture](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#3-system-architecture)
- [4. 핵심 추상화](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#4-key-abstractions)
- [5. calibration 파이프라인](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#5-the-calibration-pipeline)
- [6. 세 judge](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#6-the-three-judges)
  - [6.4 저장된 평가 비교](#64-저장된-평가-비교)
  - [6.7 재검사와 두 판정표의 교집합](#67-재검사와-두-판정표의-교집합)
- [7. provider adapter](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#7-provider-adapters)
- [8. CalibrationArtifact (schema v2.0)](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#8-the-calibrationartifact-schema-v20)
- [9. CLI 표면](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#9-cli-surface)
- [10. 빠른 시작](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#10-quick-start)
  - [10.1 Python (high-level API)](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#101-python-high-level-api)
  - [10.2 CLI](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#102-cli)
  - [10.3 MCP 서버 (Claude Code, Cursor)](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#103-mcp-server-claude-code-cursor)
- [11. 풀어본 예시](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#11-worked-examples)
- [12. 검증](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#12-validation)
- [13. 비교 포지셔닝](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#13-comparative-positioning)
- [14. 제한 사항과 범위 경계](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#14-limitations-and-scope-boundaries)
- [15. 로드맵](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#15-roadmap)
- [16. 선행 연구와 크레딧](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#16-prior-art-and-credits)
- [신뢰 및 toolkit 문서](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#trust-and-toolkit-docs)
- [부록 A: 데이터 계약](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#appendix-a-data-contracts)
- [부록 B: meta-axis → vendor-parameter 매핑](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#appendix-b-meta-axis-to-vendor-parameter-mapping)
- [부록 C: invariant](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#appendix-c-invariants)
- [부록 D: AdaptationPlan 계약](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#appendix-d-adaptationplan-contract)
- [인용](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#citing)
- [License](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md#license)

---

## 1. 문제 정의

보정 결과를 해석할 때 다음 네 가지 오류 가능성을 확인하세요.

### 1.1 training set에 대한 overfitting

학습 예제로 후보를 고르면 그 사례에만 잘 맞는 설정이 뽑힐 수 있습니다. 보정 전에 평가 문항을 분리하고 이후의 선택에도 사용하지 마세요. 학습 문항을 반복하면 불안정성은 확인할 수 있지만 처음 보는 입력의 성능은 알 수 없습니다.

### 1.2 LLM-as-judge의 self-agreement bias

채점기가 자신에게 익숙한 문체에 높은 점수를 주거나 자신도 범할 만한 실수를 놓칠 수 있습니다. 생성기와 채점기를 별도로 설정하세요. 서로 다른 제공자도 같은 약점을 가질 수 있으므로 정답 여부가 중요하다면 별도로 검증한 기준을 쓰세요.

### 1.3 calibration 축의 vendor-coupling

추론 강도와 같은 설정은 다른 모델에서 지원되지 않을 수 있습니다. 어댑터는 각 축을 제공자의 설정으로 바꾸고 지원되지 않거나 약화된 기능을 기록합니다. 비교 전에 이 기록을 확인하세요.

### 1.4 숨은 fallback과 조용한 degradation

실제 LLM SDK는 조용히 degrade합니다. reasoning-effort parameter가 로컬 endpoint에서 거부되는데도 요청은 그것 없이 진행됩니다. 구조화 출력 경로가 어떤 model에서 안 되어서 JSON이 regex로 파싱됩니다. cache-control 헤더가 일부 provider에서 무시되어 토큰 비용이 부풀려집니다. 각 경우에 calibration은 여전히 숫자를 만들어냅니다. 그 숫자들은 더 이상 provider 간에 비교할 수 없고, 운영자는 무엇이 바뀌었는지 기록이 없습니다. 이 degradation들을 명명하지 않는 calibration 프레임워크는, 하류의 CI 파이프라인에서 그것들을 보이지 않게 만듭니다.

`omegaprompt`는 이 넷 모두에 대한 응답입니다. 아래의 각 기여는 이 실패 모드 중 하나 이상을 겨냥합니다.

---

## 2. 기여

1. **Provider-neutral meta-axes.** 공개 검색 공간은 vendor-specific parameter 이름이 아니라 semantic 범주(reasoning profile, output budget bucket, response schema mode, tool policy variant)로 표현됩니다. 각 provider adapter는 meta-axis를 내부적으로 그 vendor의 native 표면에 매핑합니다. calibration artifact는 번역된 parameter(예: `effort: high`)가 아니라 meta-axis 값(예: `reasoning_profile: deep`)을 기록하므로, 같은 artifact가 vendor 간에 읽히고 replay됩니다.

2. **Execution profile.** strict mode(`guarded` profile, 기본값)는 검증을 조용히 완화하길 거부합니다 — ship-grade가 아닌 judge는 예외를 던지고, structured-schema에서 산문으로의 fallback도 예외를 던지며, 숨은 capability 손실도 예외를 던집니다. fast mode(`expedition` profile)는 통제된 경계 넘기를 허용하되, 모든 완화는 artifact에 `RelaxedSafeguard` 항목으로 기록됩니다. 두 profile은 엄격함과 도달 범위 사이의 거래를 명시적이고 audit 가능하게 만듭니다.

3. **Capability tier와 명시적 degradation 이벤트.** 각 provider는 `ProviderCapabilities` 레코드를 선언합니다(strict schema, json object, reasoning profile, usage accounting, LLM judging, tool 지원 여부; tier CORE / CLOUD / LOCAL; experimental / placeholder 플래그). adapter가 런타임에 degrade하면 — 예를 들어 거부된 `reasoning_effort` parameter 없이 재시도하면 — capability, 요청된 값, 적용된 fallback, 사용자에게 보이는 메모를 담은 `CapabilityEvent`를 방출합니다. 이 이벤트는 `EvalItemResult` → `EvalResult` → `CalibrationArtifact`를 거쳐 위로 흐르므로 하류의 diff가 capability regression을 탐지할 수 있습니다.

4. **Neutral-baseline 대 calibrated 비교.** `CalibrationArtifact`(schema v2.0)는 neutral-parameter baseline의 fitness와 calibrated best의 fitness를 나란히 기록하며, 절대·퍼센트 uplift, 그리고 두 지점 모두에서의 quality-per-cost·quality-per-latency 비율을 함께 담습니다. 리뷰어는 *최고 점수*만이 아니라 *검색이 아무것도 안 한 것 대비 무엇을 벌었는지*를 봅니다.

5. **사전 선언 임계값을 가진 held-out ship gate.** held-out 테스트 평가는 Pearson-correlation 임계값(`--min-kc4`)과 generalisation-gap 임계값(`--max-gap`)을 쓰며, 이 둘은 execution profile에서 기본값이 정해지고 artifact에 기록됩니다. 점수를 본 뒤에 임계값을 낮출 수 없습니다; 이것이 사전 선언한 held-out 평가 규칙입니다. `status = FAIL_KC4_GATE`는 구조적으로 ship-blocker입니다.

6. **세 가지 구현이 제공되는 judge 프로토콜.** `LLMJudge`는 provider의 strict-schema 파싱 경로를 씁니다; `RuleJudge`는 format / refusal / regex gate를 위한 deterministic Python predicate를 API 비용 0으로 돌립니다; `EnsembleJudge`는 rule gate가 실패하면 LLM 채점을 단락시킵니다. 셋은 단일 `Judge` 프로토콜 아래 조합되며, `PromptTarget`은 어떤 전략이 연결되어 있는지 모른 채로 이를 소비합니다.

이 기여들이 합쳐져, prompt calibration을 ergonomic한 연습에서, 출력이 점수 스프레드시트가 아니라 CI-gate-ready한 artifact인 audit 가능한 엔지니어링 파이프라인으로 바꿉니다.

---

## 3. 시스템 architecture

### 3.1 계층화된 패키지 구조

```
omegaprompt/
├── domain/        Provider-neutral contracts (enums, dataset, rubric,
│                  params, result, profiles). Depends on nothing.
├── core/          Calibration kernel (fitness, artifact I/O, walk-forward,
│                  sensitivity ranking, profile policy, run risk). Depends
│                  only on domain.
├── providers/     LLMProvider Protocol + adapter implementations
│                  (Anthropic, OpenAI / OpenAI-compatible, Gemini,
│                  local/ollama/vllm/llama_cpp). Translates meta-axes to
│                  vendor parameters, reports capabilities and degradation.
├── judges/        Judge protocol + LLM / Rule / Ensemble implementations.
│                  Depends on domain and providers.
├── targets/       CalibrableTarget protocol + PromptTarget adapter. The
│                  composition point where omega-lock's search layer plugs in.
├── reporting/     Artifact → Markdown renderer.
├── commands/      Typer subcommands: calibrate, report, diff, check-artifact.
└── cli.py         Top-level Typer application.
```

### 3.2 의존성 방향

```
       ┌──────────────────────────────────────────────────────────┐
       │                     domain/                              │
       │ (enums, dataset, params, rubric, result, profiles)       │
       └──────────────────┬───────────────────────────────────────┘
                          │ imported by
                          ▼
       ┌──────────────────────────────────────────────────────────┐
       │                     core/                                │
       │ (fitness, artifact, walkforward, sensitivity, policy)    │
       └──────────────────┬───────────────────────────────────────┘
                          │
                          ▼
       ┌──────────────────────────────────────────────────────────┐
       │                     providers/                           │
       │ (LLMProvider, ProviderRequest/Response, capabilities,    │
       │  factory, Anthropic/OpenAI/Gemini/local adapters)        │
       └──────────────────┬───────────────────────────────────────┘
                          │
                          ▼
       ┌──────────────────────────────────────────────────────────┐
       │                     judges/                              │
       │ (Judge protocol; LLMJudge, RuleJudge, EnsembleJudge)     │
       └──────────────────┬───────────────────────────────────────┘
                          │
                          ▼
       ┌──────────────────────────────────────────────────────────┐
       │                     targets/                             │
       │ (CalibrableTarget, PromptTarget)                         │
       └──────────────────┬───────────────────────────────────────┘
                          │
                          ▼
       ┌──────────────────────────────────────────────────────────┐
       │              omega-lock search engine                    │
       │   (stress, top-K unlock, grid search, walk-forward)      │
       └──────────────────┬───────────────────────────────────────┘
                          │ produces
                          ▼
       ┌──────────────────────────────────────────────────────────┐
       │   CalibrationArtifact (schema_version=2.0, JSON on disk) │
       └──────────────────────────────────────────────────────────┘
```

의존성 그래프에는 back-edge가 없습니다. `domain`은 `omegaprompt` 내부 어디에서도 import하지 않습니다. `core`는 `domain`만 압니다. `providers`와 `judges`는 search나 target 코드를 결코 import하지 않습니다. `targets`는 adapter 계층이 `CalibrableTarget` 프로토콜을 통해 `omega-lock`의 search engine에 꽂히는 단일 composition 지점입니다.

### 3.3 원칙과 adapter 사이의 경계

calibration *원칙* — sensitivity 측정, top-K unlock, grid search, 사전 선언 gate를 가진 held-out validation, hard-gate × soft-score fitness, artifact schema — 은 vendor-agnostic하며 `core/`와 `domain/`에 삽니다. *adapter 계층* — `reasoning_profile: deep`이 어떻게 vendor-native API 호출이 되는지, vendor의 usage 레코드가 어떻게 `input_tokens / output_tokens / cache_creation_input_tokens / cache_read_input_tokens`로 정규화되는지 — 은 `providers/`에 삽니다. calibration의 무결성을 평가하는 독자는 어느 vendor가 연결되어 있는지 신경 쓰지 않고 `core/`와 `domain/`을 검토할 수 있습니다. 새 provider를 온보딩하는 독자는 search 계층을 읽지 않고 `LLMProvider`를 구현할 수 있습니다.

---

## 4. 핵심 추상화

### 4.1 Meta-axes

공개 검색 공간을 이루는 여섯 개의 축:

| 축 | 타입 | 의미 | vendor-native 번역 예 |
|---|---|---|---|
| `system_prompt_variant` | `int` | `PromptVariants.system_prompts`로의 인덱스. | 메시지 수준의 system-prompt 치환. |
| `few_shot_count` | `int` | `PromptVariants.few_shot_examples`에서 가져올 예시 수. | 메시지 리스트 prefix 길이. |
| `reasoning_profile` | enum `OFF / LIGHT / STANDARD / DEEP` | target이 reasoning effort를 얼마나 쓸지. | Anthropic `thinking={"type":"adaptive"}` + `{low,medium,high}` 중의 `effort`; OpenAI `reasoning_effort`; Gemini는 native 매핑이 없어 LIGHT/DEEP에 대해 현재 `CapabilityEvent`를 기록; local: system-prompt suffix. |
| `output_budget_bucket` | enum `SMALL / MEDIUM / LARGE` | 이산화된 `max_tokens`. | `1024 / 4096 / 16000`으로 해석. |
| `response_schema_mode` | enum `FREEFORM / JSON_OBJECT / STRICT_SCHEMA` | 응답을 얼마나 엄격하게 형태 제약할지. | Anthropic `messages.create` 대 `messages.parse(output_format=...)`; OpenAI `chat.completions.create` 대 `beta.chat.completions.parse(response_format=...)`; Gemini `generate_content`에 `response_mime_type=application/json`, strict mode에서는 `response_schema`. |
| `tool_policy_variant` | enum `NO_TOOLS / TOOL_OPTIONAL / TOOL_REQUIRED` | tool-use 정책. | 평범한 chat target에서는 no-op; tool 가능한 target에서는 `tool_choice` 파생. |

`MetaAxisSpace` 레코드는 특정 실행에서 각 enum의 어떤 값이 범위 안에 있는지 선언합니다; 멤버가 하나인 리스트는 그 축을 고정 값으로 잠급니다. `ResolvedPromptParams` 레코드는 searcher가 고른 뒤의 구체적 선택을 담습니다. 두 레코드 모두 `extra="forbid"`인 Pydantic model입니다 — 알 수 없는 key는 파싱 시점에 예외를 던집니다.

### 4.2 Execution profile

두 profile이 엄격함 대 탐색의 trade-off 위에서 실무자의 위치를 포착합니다.

```python
class ExecutionProfile(str, Enum):
    GUARDED   = "guarded"     # default; blocks hidden fallbacks
    EXPEDITION = "expedition" # permits recorded boundary crossing
```

strict mode(`guarded` profile):
- `supports_llm_judge` capability가 false인 provider를 judge로 쓰길 거부합니다.
- `STRICT_SCHEMA` 요청이 그것을 들어줄 수 없는 provider에 닿으면 예외를 던집니다.
- `experimental` 또는 `placeholder` adapter를 ship-grade 자리에 부적격으로 다룹니다.
- held-out gate의 `max_gap`과 `min_kc4`에 엄격한 기본값을 씁니다.

fast mode(`expedition` profile):
- 위를 허용하되, 모든 완화가 artifact에 `RelaxedSafeguard`로 기록되고 `stayed_within_guarded_boundaries`가 `False`로 설정됩니다.
- `additional_uplift_from_boundary_crossing`은 calibrated fitness 중 얼마가 strict mode라면 막았을 작업에서 왔는지를 기록하므로, 리뷰어는 경계 넘기가 실제로 값했는지 볼 수 있습니다.

profile 선택은 단일 CLI 플래그(`--profile guarded|expedition`)이며 artifact에 `selected_profile`로 나타납니다.

### 4.3 Provider capability model

모든 `LLMProvider`는 `capabilities() -> ProviderCapabilities` 메서드를 노출합니다:

```python
class ProviderCapabilities(BaseModel):
    provider: str
    tier: CapabilityTier                    # CORE / CLOUD / LOCAL
    supports_strict_schema: bool = False
    supports_json_object: bool = False
    supports_reasoning_profiles: bool = False
    supports_usage_accounting: bool = True
    supports_llm_judge: bool = False
    ship_grade_judge: bool = False
    supports_tools: bool = False
    experimental: bool = False
    placeholder: bool = False
    notes: list[str]
```

Capability *tier*는 거친 분류입니다:

| Tier | 목적 | 예 |
|---|---|---|
| `tier_1_core_parity` | Neutral contract와 calibration 커널. 필수. | In-memory 테스트 stub, 레거시 provider shim. |
| `tier_2_cloud_grade` | 일급 cloud provider; judge ship-grade는 여전히 별도로 선언됨. | Anthropic, OpenAI, Gemini. |
| `tier_3_local` | 로컬 OpenAI-compatible 백엔드. target-eligible; 기본적으로 ship-grade judge는 아님. | Ollama, vLLM, llama.cpp, 로컬 OpenAI-compatible 서버. |

tier는 정책 입력입니다: strict mode는 judge 자리에서 tier-3 provider를 거부합니다. fast mode는 허용하며 `RelaxedSafeguard`를 기록합니다.

### 4.4 Capability event

adapter가 런타임에 degrade하면 구조화된 레코드를 방출합니다:

```python
class CapabilityEvent(BaseModel):
    capability: str          # e.g. "reasoning_profile"
    requested: str           # "deep"
    applied: str             # "off"
    reason: str              # "endpoint rejected reasoning_effort"
    user_visible_note: str   # actionable English explanation
    affects_guarded_boundary: bool = True
```

이벤트는 `ProviderResponse`에서 `EvalItemResult`를 거쳐 `EvalResult.degraded_capabilities`로, 그리고 마지막으로 `CalibrationArtifact.degraded_capabilities`로 전파됩니다. artifact를 읽는 사람은 capability 이름을 grep해서 실행 중 어떤 기능이 들어지지 않았는지 볼 수 있습니다. strict mode에서는 `affects_guarded_boundary=True`인 이벤트가 실행을 막고; fast mode에서는 그저 기록만 합니다.

### 4.5 Ship recommendation

artifact의 `ship_recommendation` 필드는 다음 중 하나를 가집니다:

```python
class ShipRecommendation(str, Enum):
    SHIP = "ship"            # OK to deploy; all gates pass
    HOLD = "hold"             # do not deploy; at least one gate fails
    EXPERIMENT = "experiment" # opt-in expedition path; not a ship verdict
    BLOCK = "block"           # structural risk exceeds the current profile
```

계산은 `status`, held-out validation 결과, hard-gate 통과율, `stayed_within_guarded_boundaries`, 그리고 막는 `CapabilityEvent`의 존재 여부로부터 deterministic합니다. 같은 artifact가 들어가면 같은 recommendation이 나옵니다 — CI 파이프라인은 산문을 해석하지 않고 `SHIP`을 화이트리스트에 넣습니다. `omegaprompt diff`는 raw metric이 개선되더라도 후보의 `BLOCK`과 `HOLD`를 regression으로 다룹니다; `EXPERIMENT`는 설계상 non-blocking으로 남습니다.

---

## 5. calibration 파이프라인

### 5.1 입력

세 파일, 모두 사용자 작성, 모두 Pydantic으로 검증됩니다:

- **`dataset.jsonl`** — 한 줄당 하나의 `DatasetItem`: `id`, `input`, 선택적 `reference`, 선택적 `metadata`.
- **`rubric.json`** — 차원별 weight와 정수 scale을 가진 `JudgeRubric`, 그리고 각각 `evaluator`(`rule` / `judge` / `post`)로 라벨된 hard gate.
- **`variants.json`** — `system_prompts` 풀과 선택적 `few_shot_examples`를 가진 `PromptVariants`.

선택적으로: `space.json`(커스텀 `MetaAxisSpace`), `test.jsonl`(이긴 것을 다시 테스트하는 held-out 테스트 슬라이스).

### 5.2 sensitivity 측정

neutral-parameter baseline 주위에서, searcher는 각 meta-axis를 그 선언된 값들에 걸쳐 perturb하고 fitness 델타를 기록합니다. 축들은 fitness-델타 분포의 Gini 계수로 순위가 매겨집니다 — 높은 Gini = 집중됨, 고-leverage; 낮은 Gini = 흩어짐, 저-신호. sensitivity는 어떤 축에 검색 예산을 쓸지에 대한 *a priori* 근거입니다.

### 5.3 Top-K unlock

Gini 변화량 기준 상위 `--unlock-k`개 축만 탐색하고 나머지는 중립값으로 고정합니다. 후보 조합 수는 탐색할 각 축의 선택지 개수를 곱한 값입니다.

### 5.4 grid search

unlock된 부분공간의 모든 조합이 평가됩니다. 각 평가는 dataset item당 하나의 provider 호출(target)에 더해, item당 하나의 judge 호출(judge가 `LLMJudge`이거나 LLM fallback이 발동된 `EnsembleJudge`인 경우)을 냅니다. 반환된 `EvalResult`는 fitness, per-item 점수, 집계 토큰 usage, latency, 그리고 모든 capability 이벤트를 기록합니다.

### 5.5 held-out replay

선택한 parameter를 별도 PromptTarget 인스턴스와 제공된 test 데이터에서 평가합니다. 독립성은 실제 입력 내용과 과거 선택 이력에 달려 있습니다. paired 재측정은 동일 사례를 다시 사용하므로 독립 holdout이 아닙니다.

### 5.6 held-out transfer gate (per-item 상관)

보정 전에 `CalibrateTuning.validation_mode`를 정합니다. 학습 점수가 0이 아니면 상대 격차는 `abs(train - test) / abs(train)`입니다. 0인 경우 `gap_status`를 확인하세요. 격차는 `--max-gap`과, 계산할 수 있는 Pearson 상관은 `--min-kc4`와 비교합니다.

- `auto`는 기존 기본값입니다. 공유 ID가 세 개 미만이면 문항별 상관을 계산할 수 없습니다.
- `paired`는 같은 ID 집합에 세 문항 이상이 있고 입력과 참조 답안도 같아야 합니다. 점수가 모두 같으면 상관을 측정할 수 없습니다.
- `disjoint`는 양쪽에 겹치는 ID나 입력 문자열이 있으면 거부합니다. 격차와 필수 게이트를 확인하세요. ID만 달라도 유사 문항이나 과거 노출 가능성은 남습니다.

상관을 측정하지 못한 경우는 상관 기준 통과로 보지 않습니다. [검증 모드](docs/profiles-and-risk-boundaries.md)와 [신뢰 범위](docs/trust-model.md)를 참고하세요.

### 5.7 artifact 방출

`CalibrationArtifact`(§8 참고)는 `--output` 경로에 pretty-print된 JSON으로 작성됩니다. 그것은 (a) Markdown 리포트를 렌더링하고, (b) 이전 실행과 diff하고, (c) 산문을 파싱하지 않고 기계가 읽는 필드로 CI를 gate하기에 충분한 정보를 담습니다.

### 5.8 preflight와 adaptation (선택적 sub-tool 생태계)

메인 파이프라인은 자신의 기본 임계값(`min_kc4 = 0.5`, `max_gap = 0.25`, `unlock_k = 3`)이 보편적으로 옳다고 가정하지 않습니다. `omegaprompt.preflight`는, 실제 환경을 측정하고 메인 파이프라인이 소비하는 공유 :class:`AdaptationPlan`을 방출하는 두 개의 *선택적* 외부 sub-tool을 위한 안정적인 plugin 계약을 정의합니다. 원칙의 *방어책* — hard-gate fitness 붕괴, held-out ship gate, sensitivity 기반 축 unlock — 은 그대로 유지되고; 오직 수치 parameter만 환경에 맞춰 튜닝됩니다.

**단독 `omegaprompt`는 preflight probe 코드를 제공하지 않습니다.** 대부분의 사용자는 그것이 결코 필요 없습니다. preflight 모듈은 다음만 노출합니다:

- **Contract** — 외부 sub-tool이 방출하는 Pydantic 타입(`PreflightReport`, `AnalyticalFinding`, `JudgeQualityMeasurement`, `EndpointMeasurement`, `PerformanceMeasurement`).
- **Adaptation 로직** — `derive_adaptation_plan(report)`는 리포트를 `AdaptationPlan`으로 매핑하고; `apply_adaptation_plan(plan, ...)`은 그 plan을 호출자의 기본값에 대해 clip해서 adaptation이 원칙을 *강화만* 할 수 있게 합니다.

두 외부 sub-tool이 꽂힙니다:

| Sub-tool | Repository / PyPI | 역할 |
|---|---|---|
| **`mini-omega-lock`** | `pip install mini-omega-lock` (separate) | **Empirical preflight.** 라이브 judge + endpoint를 probe해서 consistency, schema reliability, context margin, latency, noise floor를 측정합니다. `JudgeQualityMeasurement`, `EndpointMeasurement`, `PerformanceMeasurement`를 방출합니다. |
| **`mini-antemortem-cli`** | `pip install mini-antemortem-cli` (separate) | **Analytical preflight.** 실행 구성을 읽고 calibration trap 패턴(self-agreement bias, 소표본 transfer-gate power, rubric 집중, variant 동질성, …)을 `REAL` / `GHOST` / `NEW` / `UNRESOLVED`로 분류합니다. `AnalyticalFinding` 레코드를 방출합니다. |

둘 중 하나만 단독으로 쓸 수도 있고; 둘 다 같은 `PreflightReport`로 조합됩니다.

sub-tool이 돌고 그 결과를 `derive_adaptation_plan`에 먹이면, 도출 규칙은 원칙을 *강화만 합니다*:

```
noise_floor >= 0.05  → min_kc4: max(default, 0.50)
noise_floor >= 0.15  → min_kc4: max(default, 0.60)
noise_floor >= 0.25  → min_kc4: max(default, 0.70)
noise_floor >= 0.35  → min_kc4: max(default, 0.80)

judge_consistency < 0.60  → rescore_count = 3 (median)
judge_consistency < 0.80  → rescore_count = 2
judge_consistency < 0.70  → judge_ensemble_shift = 0.40 (RuleJudge weight up)

schema_reliability < 0.90  → schema_mode_fallback = JSON_OBJECT

projected_wall_time > 4h and unlock_k > 1  → unlock_k -= 1

small_sample_kc4_power finding (HIGH) → max_gap: min(0.40, default * 1.6)
variants_homogeneous (REAL/NEW)       → skip_axes += ["system_prompt_variant"]
```

`apply_adaptation_plan(plan, min_kc4=..., max_gap=..., unlock_k=...)`는 `min_kc4`에 `max`를, `max_gap`에 `min`을, `unlock_k`에 `min`을 쓰므로, tolerance를 넓히려는 plan은 호출자의 구성으로 clip됩니다(부록 C invariant 10과 동반 테스트 `test_apply_plan_never_weakens_kc4` 참고).

단독 `omegaprompt`는 이 서브시스템 전체를 무시하고 선언된 기본값으로 돕니다. `mini-omega-lock` + `mini-antemortem-cli`로 보강된 calibration은 override가 artifact에 완전히 audit 가능한 plan을 만들고, 파이프라인은 약한 인프라에서 시끄럽게 실패하는 대신 원칙 안에서 adapt합니다.

---

## 6. 세 judge

```python
class Judge(Protocol):
    name: str

    def score(
        self,
        *,
        rubric: JudgeRubric,
        item: DatasetItem,
        target_response: str,
    ) -> tuple[JudgeResult, dict[str, int]]: ...
```

### 6.1 LLMJudge

`ResponseSchemaMode.STRICT_SCHEMA`를 통해 `LLMProvider`에 위임합니다. Anthropic은 `messages.parse`를, OpenAI는 `beta.chat.completions.parse`를 쓰고, Gemini는 로컬 Pydantic 검증 전에 Google GenAI SDK를 통해 `response_schema`를 요청합니다. regex fallback도, 산문에서 구조로의 추론도 없습니다. strict mode에서 `LLMJudge`는 `supports_llm_judge` capability가 false인 provider에서 돌기를 거부합니다; 별도의 run-risk 정책은 여전히 ship-grade가 아닌 judge를 strict-mode 경계 문제로 다룹니다.

### 6.2 RuleJudge

rubric에서 `evaluator="rule"`을 선언한 hard gate만 평가합니다. 각 rule은 deterministic Python 호출 가능 객체(`default_no_refusal()`, `default_non_empty()`, `json_object_check()`, `regex_check(name, pattern)`, 또는 사용자 제공 lambda)입니다. LLM 호출 없음, API 비용 0, 실행 간 재현 가능. 차원은 채점되지 않습니다; `RuleJudge`는 보통 단독으로 쓰기보다 `LLMJudge`와 조합됩니다.

### 6.3 EnsembleJudge

`EnsembleJudge`는 모든 규칙 검사를 먼저 수행합니다. 하나라도 명시적으로 실패하면 추가 채점 없이 최저 점수를 반환합니다. 모두 통과하면 다음 채점기가 차원별 점수와 나머지 채점 게이트를 채웁니다. 절감액은 생략한 호출 수와 단가에 따라 달라집니다.

```python
from omegaprompt import EnsembleJudge, LLMJudge, RuleJudge, make_provider
from omegaprompt.judges.rule_judge import default_no_refusal, json_object_check

judge_provider = make_provider("anthropic")
rule = RuleJudge(checks=[default_no_refusal(), json_object_check("format_valid")])
llm = LLMJudge(provider=judge_provider)
judge = EnsembleJudge(rule_judge=rule, fallback=llm)
```

### 6.4 저장된 평가 비교

같은 테스트 문항에서 기존 설정을 후보로 바꿀 근거가 있는지 판단할 때 쓰는 **선택형 Python API**입니다. 왼쪽은 기존 설정, 오른쪽은 후보입니다. `PromptTarget.evaluate`가 반환한 두 `EvalResult`의 JSON 원문이 필요합니다. `CalibrationArtifact`나 보고서의 반올림된 평균만으로는 문항별 판정을 복원할 수 없습니다.

기본 보정 과정은 학습 데이터에서 설정을 고릅니다. `validation_mode="paired"`는 같은 사례의 반복 일관성을 보고, `disjoint`는 겹치지 않는 사례에서 성능을 확인합니다. 두 모드 모두 아래 비교를 자동 실행하지 않습니다. CLI, MCP, 스키마 v2.0, 사전검사, `diff`, `gate`는 그대로입니다. 비교에서 `SWITCH`가 나와도 실패한 게이트가 풀리거나 배포가 승인되지는 않습니다.

#### 결과를 보기 전에 비교 방법 고르기

아래 모듈은 `omegaprompt.core`에서 가져옵니다. 전체 문항 수를 `N`, 공백 하나라도 달라진 응답 쌍의 수를 `D`로 둡니다. 각 행은 별도 선택지입니다. 여러 방법을 실행하면 비용도 각각 듭니다.

| 확인할 질문 | 함수 | 판정 기준 | 추가 채점 |
|---|---|---|---|
| 저장된 점수가 계산과 맞는가? | `replay.replay_scores` | 한쪽 점수를 재계산하고 불일치 시 `JudgeError` | 0회 |
| 후보의 평균 점수가 올랐는가? | `paired.compare_saved` | 후보의 모든 게이트 통과, 평균 차이 `1e-12` 초과 | 0회 |
| 상대 채점기도 같은 점수를 주는가? | `cross_judge.compare_crossed` | 저장 판정 `SWITCH`, 양쪽 점수와 게이트 결과의 정확한 일치 | 최대 `2D`회 |
| 두 채점기 모두 충분한 개선을 확인하는가? | `judge_margin.compare_margin` | 저장 판정 `SWITCH`, 저장 평균과 각 채점기 기준 평균 모두 최소 개선 폭 충족 | 최대 `2D`회 |
| 가능한 모든 정답 문자열을 미리 아는가? | `judge_anchor.compare_anchored` | 최악의 경우에도 정답률 개선, 점수 차이 기준도 충족 | 최대 `2D`회 |
| 관찰한 응답 두 개의 정오만 확인할 수 있는가? | `judge_verdicts.compare_verified` | 판정 오류를 감안한 정답률 하한과 점수 차이 기준 충족 | 최대 `2D`회 |
| 정답률을 높이는 대신 특정 점수가 낮아져도 되는가? | `judge_objective.compare_objective` | 저장 판정 `KEEP` 또는 `SWITCH`, 정답률 하한·보호 차원·게이트 충족 | 최대 `2D`회 |
| 불확실한 행 중 무엇부터 다시 볼까? | `judge_recheck.recheck_step` | 다음 검사 순서만 정함 | 0회, 외부 검증 별도 |
| 오류가 있을 수 있는 두 표를 함께 쓰면 충분한가? | `judge_intersection.compare_intersection` | 두 표에 공통으로 가능한 최악의 결과에 목표 정책 적용 | 최대 `2D`회 |

#### 비교 가능한 기록을 남기는 순서

1. **평가 전에** 문항과 순서, 평가 기준표, 후보 목록, 테스트 절차, 채점기를 정합니다. 최소 개선 폭, 정오 규칙, 채점 예산, 증거 출처와 하락을 허용할 차원도 미리 정해 정책 핀을 따로 보관합니다. 결과를 보고 유리한 정책을 고르면 테스트 데이터가 선택에 쓰입니다.
2. `LLMJudge`를 쓰는 `PromptTarget`이면 `omegaprompt.targets.paired_context`의 `capture_context(target, protocol, split="test")`를 **양쪽에서 각각** 호출합니다. `capabilities()`가 로컬에서 고정된 값을 반환하는 어댑터만 사용합니다. 확인된 배포 버전이 있으면 비밀 정보가 없는 `target_revision`과 `judge_revision`을 전달합니다. 이 함수는 후보와 채점 설정 등을 요약합니다. 주소가 같아도 서버의 모델은 달라질 수 있습니다.
3. `use_cache=False`로 새로 평가하고 `model_dump_json()` 원문, 역할, 해당 실행의 입력으로 즉시 `bind_evaluation`을 호출합니다. 두 핀을 원본과 분리해 보관합니다. JSON 서식을 바꾸면 핀도 달라집니다. 캐시 재생은 새 관측이 아닙니다. 첫 번째 설정을 두 번째에 복사하거나 나중에 누락된 핀을 재구성하지 마세요.
4. `compare_saved`는 핀, 문항 순서와 개수, 점수 재계산 결과, 실행 경계, 모델·채점기 정보와 실제 적용된 설정을 대조합니다. 보정 축 중 시스템 프롬프트 인덱스만 달라도 됩니다. 요청 키와 별칭의 충돌, 기능 저하, 경계 경고, 필수 자료 누락은 `DEFER` 사유입니다. 핀은 신뢰하는 원본과 달라졌는지 확인하는 수단입니다. 출처의 진위나 확정 시점까지 증명하지는 않습니다.

다음 코드는 로컬 어댑터와 규칙 채점기를 사용합니다. 사용자 정의 채점기에서는 예시처럼 다섯 필드에 비어 있지 않은 문자열을 넣습니다. 두 후보의 응답은 같습니다. `RuleJudge`가 점수를 척도의 최솟값으로 두기 때문에 최종 점수가 0이어도 빈 응답 검사는 통과합니다.

```python
from hashlib import sha256
from omegaprompt import Dataset, JudgeRubric, PromptTarget, PromptVariants, ProviderResponse, RuleJudge
from omegaprompt.core.paired import bind_evaluation, compare_saved
from omegaprompt.core.replay import replay_scores
from omegaprompt.judges.rule_judge import default_non_empty

class Local:
    name, model = "synthetic", "constant-v1"

    def call(self, request):
        return ProviderResponse(text="42")

data = Dataset.from_items([dict(id="n", input="6 * 7")])
rubric = JudgeRubric(
    dimensions=[dict(name="style", weight=1, description="Clarity")],
    hard_gates=[dict(name="non_empty", description="Has text", evaluator="rule")],
)
variants = PromptVariants(system_prompts=["a", "b"])
target = PromptTarget(dataset=data, rubric=rubric, variants=variants,
                      target_provider=Local(), judge=RuleJudge(checks=[default_non_empty()]))
pair = {}
for index, role in enumerate(("left", "right")):
    context = dict(split="test", target=target.target_provider.model, judge=target.judge.name,
                   protocol="constant-v1/non-empty", variants=sha256(variants.model_dump_json().encode()).hexdigest())
    spec = dict(dataset=data, rubric=rubric, context=context)
    params = dict(target.neutral_params(), system_prompt_variant=index)
    raw = target.evaluate(params, use_cache=False).model_dump_json()
    pair[role] = raw
    pair[role + "_pin"] = bind_evaluation(raw, role=role, **spec)
    assert replay_scores(raw, dataset=data, rubric=rubric)[0].gates_passed

decision = compare_saved(**pair, **spec)
assert (decision["action"], decision["ties"]) == ("KEEP", 1)
```

유효한 후보 기록에서 필수 게이트가 하나라도 실패하면 `BLOCK`입니다. 그 외에는 게이트 실패 문항을 0점으로 두고 정규화한 가중 점수 차이를 계산합니다. `gain`, `wins`, `ties`, `loss_ids`, `blocked_ids`가 반환됩니다. 판정은 표시용 실수로 변환하기 전에 정확한 점수 단위로 계산하며 허용 오차와 같은 차이는 `KEEP`입니다. `DEFER`는 판단을 보류하라는 뜻입니다. 빠진 지표를 0으로 간주하지 말고 문항 ID를 공유하기 전에 공개 범위를 확인하세요.

### 6.5 교차 채점과 최소 개선 폭

원래 사용한 두 채점기를 별도 객체로 제공하고 실제 구성이 맞는지 독립적으로 확인합니다. 여기서 교차 채점은 같은 절차 아래 **상대편의 저장 응답을 채점**하는 일입니다. 두 평가 사이에 채점기 설정을 바꾸면 비교 요건이 깨집니다. 같은 잘못된 기준을 쓴다면 두 채점기가 모두 동의해도 오판할 수 있습니다.

- `compare_crossed`는 동일 응답의 기존 점수가 일치하는지 먼저 확인합니다. 변경 행마다 오른쪽 채점기가 기존 답을, 왼쪽 채점기가 후보 답을 평가합니다. 차원별 점수와 게이트 결과가 원래 기록과 같아야 합니다. 메모나 사용량은 달라도 됩니다.
- `compare_margin`은 개별 점수가 달라도 됩니다. 저장된 평균 차이와 각 채점기가 매긴 후보 평균에서 기존 평균을 뺀 값이 모두 `min_gain_bp / 10000` 이상이어야 합니다. 1부터 10,000까지의 정수를 사용합니다. 예를 들어 50bp는 정규화한 점수로 0.005입니다. 양쪽 저장 점수와 추가 채점 모두 게이트를 통과해야 합니다. 동일 응답은 채점기별 차이가 0이고 분모 `N`에 남습니다.
- 오른쪽 채점기가 기존 답부터 채점합니다. 이 단계에서 미달하면 반대쪽 채점을 생략합니다. 기본값 `early_stop=False`는 유효한 채점이면 해당 방향을 끝까지 계산합니다. `early_stop=True`에서는 남은 점수가 모두 최선이어도 기준에 미달할 때만 미리 보류할 수 있습니다. 조기 승인은 없습니다.

조기 중단을 쓰거나 일부 행에만 정오 판정이 있어도 `max_scores >= 2 * D`를 확보하세요. 추가 채점이 필요한 경로에서 `SWITCH`는 정확히 `2D`회가 들고 마지막 검사에서 탈락해도 같은 비용이 들 수 있습니다. `extra_scores`는 실패를 포함한 `score` 호출 시도 횟수입니다. 최초 평가, 외부 검증, 제공자 내부 재시도, 토큰 및 요금은 별도입니다. 비교는 응답을 다시 생성하지 않습니다. 원격 채점기에 문항·참조 답안·응답을 보내기 전에 권한을 확인하세요. 채점기 부재, 잘못된 점수, 기능 저하, 예산 부족 시 보류합니다.

### 6.6 정답 집합과 판정표, 목표 정책

**정답 집합**은 허용되는 문자열을 빠짐없이 나열할 수 있을 때 씁니다. 예를 들어 `42`만 정답인 문항은 생성 전에 `bind_anchors(dataset=data, anchors=[{"id": "n", "accepted": ["42"], "exhaustive": True}])`로 고정합니다. ID와 문항별 정답은 중복될 수 없고 빈 문자열을 허용하지 않습니다. 공백까지 그대로 비교하며 `reference`를 자동으로 정답으로 쓰지 않습니다. 완전한 목록이 없는 행은 생략합니다. 확인된 순승이 `S`개이고 미확인 변경이 `U`개라면 가능한 개선 폭은 `(S-U)/N`부터 `(S+U)/N`까지입니다.

**판정표**는 가능한 답 전체를 열거할 필요 없이 실제 두 답만 검증할 때 씁니다. 평가 전 이진 규칙과 0 이상의 정수 `max_bad_rows`를 정하고 규칙의 SHA-256 값 `rule_pin`을 따로 보관합니다. 별도 검증자가 어느 쪽 답인지 모르는 상태에서 판정하거나 결정적 검사를 사용합니다. 역할을 복원한 뒤 `{"id": "n", "left_ok": None, "right_ok": True}` 같은 행을 양쪽 평가 핀, 규칙 핀, 오류 한도와 함께 `bind_verdicts`에 넣습니다. 행 순서와 `verdict_pin`을 보존하세요. 미확인 값은 양쪽 가능성을 모두 열어 둡니다. 한 행의 오류로 두 비트가 바뀌어 승리가 패배가 될 수도 있습니다. 한도 안에서는 오류의 독립성을 요구하지 않습니다.

`verdict_bounds`는 변경 행의 **정답 수 순증** 하한과 상한을 반환합니다. 직접 호출할 때는 생략된 변경 행마다 `(None, None)`을 넣으세요. 동일 응답은 순증이 0이며 양쪽 판정이 알려졌다면 서로 같아야 합니다. 목표는 `ceil(N * min_gain_bp / 10000)`입니다. 상한도 미달하면 `truth_insufficient`, 상한은 충분하나 하한이 미달하면 `truth_unknown`으로 추가 채점 없이 보류합니다. 정답 집합 방식과 `compare_verified`는 저장 판정이 `SWITCH`일 때만 정답률을 검사하고 조기 중단을 켠 점수 차이 검사를 이어갑니다. `KEEP`은 유지됩니다.

**목표 정책**은 정답률을 우선하는 별도 선택지입니다. 평가 전에 `bind_objective`로 규칙·오류 한도·최소 개선 폭·데이터·평가 기준·설정과 `advisory_dimensions`를 고정합니다. 모든 차원의 가중치가 양수이고 필수 게이트가 하나 이상이어야 합니다. 하락을 허용할 차원을 한 개 이상 중복 없이 지정합니다. 예를 들어 정확성을 보호하면서 간결성 점수 하락을 허용하면 저장 판정 `KEEP`도 `SWITCH`가 될 수 있습니다. 각 보호 차원의 합계는 저장 점수와 두 채점기 각각에서 감소할 수 없습니다. 다른 차원의 상승으로 상쇄할 수 없습니다. 모든 차원에 하락을 허용해도 점수의 유효성과 게이트는 계속 검사합니다. 이 정책은 가중 평균의 최소 개선 폭을 보장하지 않습니다. 저장 판정이 `BLOCK`이나 `DEFER`이면 어느 경로든 중단합니다.

### 6.7 재검사와 두 판정표의 교집합

**재검사**는 목표 정책이 `truth_unknown`을 반환하고 최초 변경 행의 판정이 모두 있으며 오류가 최대 한 행일 때 사용합니다. 같은 규칙으로 독립적으로 검사할 무오류 검증자가 필요합니다. 원본용 `max_bad_rows=1`과 검증용 `0`을 같은 규칙과 목표로 평가 전에 각각 고정합니다. 변경 행만 데이터 순서로 모아 0부터 번호를 붙입니다. `checks=[]`에서 시작해 `ASK`가 요청한 `(next_index, old_ok, new_ok)`만 순서대로 추가합니다. 검증자에게 답의 출처와 이전 판정을 가립니다. 순서 위반, 중복, 종료 후 추가 검사는 `ValueError`입니다.

| 상태 | 다음 행동 |
|---|---|
| `PRIMARY` | 최초 표와 한 행 오류 정책을 유지합니다. |
| `ASK` | 요청받은 한 쌍만 검증합니다. 신뢰할 수 없으면 중단합니다. |
| `SUBSET` | 확인한 행만 제출하고 나머지는 미확인으로 둡니다. |
| `CORRECTED` | 최초 불일치 행만 바꿔 전체 표를 제출합니다. 단일 오류 한도와 무오류 재검사가 전제입니다. |
| `BELOW` | 가정 안에서 목표에 도달할 수 없으므로 중단합니다. |

`SUBSET`의 하한을 구할 때는 확인하지 않은 변경 행을 모두 손실로 계산합니다. 네 문항의 답이 바뀌었고 정답 수를 하나 늘리는 것이 목표라고 합시다. 두 문항의 개선을 확인해도 동점 두 건이 미확인이면 하한은 `2 - 2 = 0`이므로 한 번 더 검사를 요청합니다. 손실을 한 건으로 제한하려면 최초 표의 오류 한도에 의존해야 합니다. 확인하지 않은 동점을 검증된 행으로 제출하지 마세요.

두 판정이 모두 동점이어도 비트가 다르면 불일치가 우선합니다. `CORRECTED`만으로 확인한 행이 충분한지는 알 수 없습니다. 그 행만 쓸 수 있는지 따로 확인하려면 나머지를 미확인으로 놓고 `verdict_bounds(rows, max_bad_rows=0)[0] * 10000 >= N * min_gain_bp`인지 검사합니다. 최초 오류 한도가 의심스러우면 미확인 행까지 검증됐다고 간주하지 마세요. 검증된 표에는 새 판정 핀을 만들고 미리 정한 무오류 정책과 전체 채점 예산으로 `compare_objective`를 다시 호출합니다. 재검사 상태는 승인 판정이 아닙니다. 이 순서는 명시한 종료 조건에서만 최악의 검사 횟수를 최소화합니다. 최대 `D`행을 확인하며 한 번의 계획 계산은 선형 시간입니다.

**교집합**은 미리 고른 두 출처가 같은 규칙으로 판정할 때 씁니다. 평가 전에 `bind_intersection`을 호출합니다. `context`는 내장 `dict`만 허용합니다. `OrderedDict` 등 하위형은 목표 정책 단독으로는 허용될 수 있지만 여기서는 거부합니다. 문항 순서대로 빠짐없이 채운 표 두 개를 각각 `max_bad_rows=1`로 고정합니다. 각 행에는 실제 불리언 두 개가 필요하며 동일 응답은 같은 표 안에서 좌우 값이 같아야 합니다. `intersection_bounds`에는 변경 행만 넣습니다.

`compare_intersection`은 저장 판정이 `BLOCK` 또는 `DEFER`이면 교집합 정책을 검사하거나 비용 추정치를 대조하기 전에 추가 채점 없이 그 판정을 반환합니다. 저장 판정이 `KEEP` 또는 `SWITCH`일 때 각 기록 안에서 최상위와 메타데이터의 `estimated_cost_units`를 대조하는 함수는 `compare_intersection`뿐입니다. 두 값은 서로 같고 0 이상인 유한한 수여야 하며 불리언은 허용하지 않습니다. 값이 다르면 핀이 일치해도 재채점 전에 보류합니다. `compare_objective`를 비롯한 다른 비교 함수는 이때도 `SWITCH`를 반환할 수 있습니다. 예산을 정할 때는 비용 추정치를 별도로 확인하세요.

두 표가 같은 행에서 함께 틀릴 수 있습니다. 한 행만 다르면 그 행에서만 오류가 가능합니다. 두 행이 다르면 각 표가 한 행씩 틀린 셈입니다. 변경 행 중 세 행 이상 다르면 공통으로 가능한 판정이 없어 `compare_intersection`이 `inconsistent`로 보류합니다. `intersection_bounds`를 직접 호출하면 잘못된 판정 쌍이나 빈 교집합에 대해 `ValueError`가 발생합니다. 세 번째 불일치에서 멈출 수 있으므로 오류 메시지로 이후 행의 유효성을 판단하지 마세요. 최악의 경우에도 목표를 충족하면 목표 정책의 보호 검사를 한 번 실행합니다. 하한 계산에 쓴 가상의 표는 관측 증거로 쓸 수 없습니다.

```python
from omegaprompt.core.judge_intersection import intersection_bounds
from omegaprompt.core.judge_recheck import recheck_step
from omegaprompt.core.judge_verdicts import verdict_bounds

win = (False, True)
a = [win, win, (False, False)]
b = [win, win, (True, True)]
assert verdict_bounds(a, max_bad_rows=1) == (0, 3)
assert intersection_bounds(a, a) == (0, 3)
assert intersection_bounds(a, b) == (1, 3)
assert verdict_bounds([win, win, (None, None)], max_bad_rows=0) == (1, 3)

args = dict(observations=a, total_items=4, min_gain_bp=2500)
assert recheck_step(**args, checks=[]) == dict(state="ASK", next_index=0, checked=0)
assert recheck_step(**args, checks=[(0, *win), (1, *win)])["state"] == "SUBSET"
```

위 예제는 네 문항 중 세 답이 바뀌고 목표가 순승 한 개인 경우입니다. 두 표가 같으면 한 승리가 함께 뒤집힐 수 있습니다. 동점 행에서 판정이 갈리면 앞의 두 승리는 유지됩니다. 재검사 예제는 따로 두 번의 무오류 확인을 가정합니다. 두 출처가 잘못된 정답표나 같은 편향을 공유하면 오류 한도를 함께 초과할 수 있습니다. 한도, 규칙, 출처, 눈가림, 채점기의 일관성을 뒷받침하지 못하면 보류하세요. 이 계산만으로 통계적 유의성이나 향후 성능은 알 수 없습니다.

### 6.8 2.2.8에서 옮기기

기존 산출물과 보정 설정을 유지하세요. 원래 핀이나 사전 정책이 빠졌다면 새로 평가합니다. 과거 결과에 맞춰 정책을 소급 적용하지 마세요. 사용자 정의 `RuleCheck`와 `JudgeResult.gate_results`에는 실제 불리언을 사용하고 선언한 게이트 이름을 정확히 채웁니다. 규칙이 명시적으로 실패하면 앙상블 채점기는 모든 규칙 결과와 최저 점수를 남기고 멈출 수 있습니다. 누락을 성공으로 간주하지 않습니다. 일괄 채점이 실패하면 이전 문항 점수도 지웁니다.

패키지 설치 후 소스 루트에서 `python examples/evidence_comparison.py`로 [전체 오프라인 예제](https://github.com/hibou04-ops/omegaprompt/blob/main/examples/evidence_comparison.py)를 실행하세요. 고정된 산술 규칙과 로컬 어댑터로 각 경로를 확인합니다. 실행 결과와 확인 방법은 [2.3.0 릴리스 노트](https://github.com/hibou04-ops/omegaprompt/blob/main/docs/release/releases/v2.3.0.md)에 있습니다.

---

## 7. provider adapter

### 7.1 capability 선언

모든 adapter는 `ProviderCapabilities` 레코드를 선언합니다. 내장 adapter:

| Provider | Tier | Strict schema | JSON object | Reasoning | Ship-grade judge | 메모 |
|---|---|---|---|---|---|---|
| `anthropic` | cloud | yes | yes | yes | yes | `messages.parse` + 명시적 `cache_control`. |
| `openai` | cloud | yes | yes | yes | yes | `beta.chat.completions.parse`; 미지원 endpoint에서 `reasoning_effort`를 떨구고 이벤트를 기록. |
| `gemini` | cloud | yes | yes | no | no | Google GenAI `generate_content`; target/freeform/json-object와 `response_schema` + 로컬 Pydantic 검증을 통한 strict schema 지원. strict-mode judge로서 ship-grade로 표시되지 않음. |
| `ollama` / `local` / `vllm` / `llama_cpp` | local | best-effort | yes | no | no | target-eligible; strict mode에서 LLM-judge 자리 거부. |

### 7.2 Anthropic

freeform과 JSON-object 모드에는 `messages.create`(Anthropic이 native `response_format={"type":"json_object"}`를 노출하지 않으므로 JSON 출력을 지시하는 system-prompt suffix와 함께); `STRICT_SCHEMA`에는 `messages.parse(output_format=T)`. system 블록은 항상 `cache_control={"type":"ephemeral"}`로 감싸여서, calibration 실행 중 반복되는 judge 호출이 prompt cache를 칩니다. reasoning profile은 `thinking={"type":"adaptive"}`에 더해 `output_config.effort`로 매핑됩니다.

### 7.3 OpenAI 및 OpenAI-compatible

freeform에는 `chat.completions.create`, JSON 모드에는 `response_format={"type":"json_object"}`; `STRICT_SCHEMA`에는 `beta.chat.completions.parse(response_format=T)`. non-OFF reasoning profile에는 `reasoning_effort`가 시도되며; endpoint가 그 parameter를 거부하면(일부 compatible endpoint가 그렇습니다) adapter는 그것 없이 재시도하고 fallback을 명명하는 `CapabilityEvent`를 방출합니다. `base_url`을 받으므로 모든 OpenAI-compatible endpoint(Azure OpenAI, Groq, Together.ai, OpenRouter, 로컬 vLLM / Ollama)가 drop-in target이나 judge가 됩니다.

### 7.4 Gemini

공식 Google GenAI SDK(`google-genai`)를 씁니다. freeform과 JSON-object target 호출이 지원됩니다. `STRICT_SCHEMA`는 활성화되면 Gemini `response_schema`를 쓰고, 반환 전에 응답을 요청된 Pydantic model에 대해 여전히 검증합니다. native strict schema가 불가하면, strict mode는 degrade하는 대신 예외를 던지고; fast mode는 JSON-object 출력에 더해 로컬 Pydantic 검증으로 fallback하고 `CapabilityEvent`를 기록할 수 있습니다.

Gemini는 freeform과 JSON-object 실행에 target-eligible합니다, 특히 `reasoning_profile`을 `OFF`나 `STANDARD`로 잠근 경우에. `LIGHT`와 `DEEP` reasoning profile은 이 adapter가 그것들을 native Gemini 컨트롤로 매핑하지 않으므로 `CapabilityEvent`를 방출합니다. Gemini는 judge로 쓸 수 있지만 `ship_grade_judge=False`라서, strict-mode artifact를 그것만으로 ship-ready로 다뤄선 안 됩니다. Gemini judge 경로는 fast mode에서 쓰거나, capability 정책을 바꾸기 전에 judge 신뢰성을 독립적으로 검증하세요.

### 7.5 로컬 endpoint

로컬 OpenAI 호환 백엔드는 실험용 대상입니다. 내장 어댑터로 로컬 채점기를 쓰는 경우 `expedition`에서의 탐색 용도로 한정하세요. 로컬 호출이 성공해도 클라우드 채점기와 동등한 성능이 입증되지는 않습니다.

### 7.6 확장

```python
class LLMProvider(Protocol):
    name: str
    model: str
    def call(self, request: ProviderRequest) -> ProviderResponse: ...
    def capabilities(self) -> ProviderCapabilities: ...
```

두 메서드를 구현하세요. `providers/factory.py`에 등록하세요. 다른 건 아무것도 바뀌지 않습니다 — search 계층, judge, target, artifact schema 전부 그대로입니다.

---

## 8. CalibrationArtifact (schema v2.0)

schema는 일부러 풍부합니다. artifact는 그 실행의 기록 시스템이고, 리뷰어는 무엇도 다시 도출할 필요가 없어야 합니다.

```json
{
  "schema_version": "2.0",
  "engine_name": "omegaprompt",
  "method": "p1",
  "unlock_k": 3,
  "selected_profile": "guarded",

  "neutral_baseline_params": {
    "system_prompt_variant": 0,
    "few_shot_count": 0,
    "reasoning_profile": "standard",
    "output_budget_bucket": "medium"
  },
  "neutral_fitness": "<float>",

  "calibrated_params": {
    "system_prompt_variant": 2,
    "few_shot_count": 1,
    "reasoning_profile": "deep"
  },
  "calibrated_fitness": "<float>",

  "best_params": { "...": "mirror of calibrated_params for backward-compat" },
  "best_fitness": "<float>",

  "uplift_absolute": "<float>",
  "uplift_percent": "<float>",
  "quality_per_cost_neutral": "<float>",
  "quality_per_cost_best": "<float>",
  "quality_per_latency_neutral": "<float>",
  "quality_per_latency_best": "<float>",

  "walk_forward": {
    "train_best_fitness": "<float>",
    "test_fitness": "<float>",
    "generalization_gap": "<float>",
    "validation_mode": "auto | paired | disjoint",
    "shared_item_count": "<integer>",
    "kc4_status": "COMPUTED | MISSING_PER_ITEM_SCORES | ...",
    "kc4_correlation": "<float-or-null>",
    "max_gap_threshold": "<float>",
    "min_kc4_threshold": "<float-or-null>",
    "passed": true
  },

  "hard_gate_pass_rate": "<float>",
  "sensitivity_ranking": [
    { "axis": "system_prompt_variant", "gini_delta": "<float>", "rank": 0 },
    { "axis": "reasoning_profile",     "gini_delta": "<float>", "rank": 1 },
    { "axis": "few_shot_count",        "gini_delta": "<float>", "rank": 2 }
  ],

  "boundary_warnings": [],
  "degraded_capabilities": [],
  "relaxed_safeguards": [],
  "stayed_within_guarded_boundaries": true,
  "additional_uplift_from_boundary_crossing": "<float>",
  "guarded_boundary_crossed": false,

  "ship_recommendation": "ship",
  "status": "OK",
  "rationale": "passed",

  "target_provider": "openai",
  "target_model":    "gpt-4o",
  "target_capabilities": { "tier": "tier_2_cloud_grade", "supports_strict_schema": true, "ship_grade_judge": true, "...": "..." },
  "judge_provider": "anthropic",
  "judge_model":    "claude-opus-4-7",
  "judge_capabilities": { "tier": "tier_2_cloud_grade", "supports_llm_judge": true, "ship_grade_judge": true, "...": "..." },

  "usage_summary": { "input_tokens": "<integer>", "output_tokens": "<integer>", "cache_read_input_tokens": "<integer>" },
  "latency_summary_ms": { "target_p50": "<float>", "judge_p50": "<float>" },
  "cost_basis": "normalized_token_units",
  "n_candidates_evaluated": "<integer>",
  "total_api_calls": "<integer>"
}
```

핵심 구조적 선택: `neutral_baseline`과 `calibrated`가 명시적인 `uplift_absolute` / `uplift_percent` 필드와 함께 나란히 기록됩니다. 정확한 값은 생성된 artifact나 claim ledger에 속합니다; 위 스니펫은 벤치마크 성능이 아니라 형태를 문서화합니다.

---

## 9. CLI 표면

### 9.0 Exit-code 계약

모든 CLI 명령은 같은 계약을 씁니다:

- `0` — 명령이 완료되었고 요청된 gate/실패 조건이 발동하지 않음.
- `1` — CI gate 실패: calibration status가 non-OK, transfer-gate/hard-gate 실패, gate 모드에서 `ship_recommendation`이 `hold` 또는 `block`, artifact regression, 또는 `check-artifact --strict`가 무결성 오류 발견.
- `2` — environment/config/tooling/input 문제: provider env var 누락, 알 수 없는 provider, 의존성 누락, 잘못된 CLI 인자, 읽을 수 없는 파일, 또는 non-checker 명령에 전달된 잘못된 artifact. 해당하는 경우 stderr는 `TOOLING_MISSING`, `ENVIRONMENT_BLOCKED`, `INVALID_ARTIFACT` 같은 명시적 prefix를 씁니다.

### 9.1 `omegaprompt calibrate`

End-to-end 실행: 입력 파싱, target + judge 빌드, `omega_lock.run_p1` 호출, `CalibrationArtifact` 방출.

```bash
omegaprompt calibrate train.jsonl \
  --rubric rubric.json \
  --variants variants.json \
  --test test.jsonl \
  --profile guarded \
  --target-provider openai   --target-model gpt-4o \
  --judge-provider anthropic \
  --method p1 --unlock-k 3 \
  --output artifact.json
```

기본 동작은 CI-gate 지향입니다. Exit code: artifact가 CI-clean일 때(`status == OK`이고 `ship_recommendation`이 `hold`/`block`이 아닐 때) `0`, status가 non-OK이거나 `ship_recommendation`이 `hold`/`block`일 때 `1`, 그리고 provider 자격 증명 누락·알 수 없는 provider·의존성 누락 같은 CLI 인자·environment·tooling 문제에 `2`. 여전히 artifact를 쓰고 출력하는 advisory 로컬 실행을 원할 때만 `--no-fail-on-gate`를 쓰세요.

### 9.2 `omegaprompt report <artifact.json>`

유효한 artifact를 Markdown으로 렌더링합니다(PR 설명, CI step 출력, 사람 리뷰용). ship/no-ship 결정을 내리지 않습니다: 유효한 artifact는 `0`으로 종료; 잘못된 artifact 입력은 `2`로 종료.

```bash
omegaprompt report artifact.json > report.md
```

### 9.3 `omegaprompt diff <old.json> <new.json>`

두 artifact를 비교합니다. 새 실행이 다음 중 어느 하나라도 regression하면 `1`로 종료: `calibrated_fitness`, `walk_forward.test_fitness`, `hard_gate_pass_rate`, `quality_per_cost_best`, `quality_per_latency_best`, `stayed_within_guarded_boundaries`(true→false가 regression), non-OK status, 또는 `{hold, block}` 안의 `ship_recommendation`. 잘못된 artifact 입력은 `2`로 종료. CI용으로 의도됨; `--no-fail-on-regression`은 regression을 출력하지만 `0`으로 종료.

```bash
omegaprompt diff previous.json artifact.json   # exit 1 on regression
```

### 9.4 `omegaprompt check-artifact <artifact.json>`

network 없는 artifact 무결성 검사기를 돕니다. `--strict` 없이는 findings를 보고하고 파일이 접근 불가가 아닌 한 `0`으로 종료. `--strict`로는 무결성 오류가 `1`로 종료; 접근 불가 파일 / environment-blocked 읽기는 `2`로 종료. `--json`은 기계가 읽는 CI 결과를 방출.

`omegacal` CLI 바이너리는 마이그레이션 동안 호환 alias로 남습니다. `omegaprompt`가 primary CLI이자 PyPI 배포 이름입니다; `omegacal`은 PyPI 배포 정체성이 아닙니다.

---

## 10. 빠른 시작

```bash
pip install omegaprompt              # core (CLI + runtime entrypoints)
pip install "omegaprompt[mcp]"       # adds the MCP server for Claude Code / Cursor
```

omegaprompt는 같은 calibration 커널 위에 세 개의 호출 표면을 노출합니다: **Python high-level API**(연산당 한 호출, agent-callable), **CLI**(사람 주도, 어떤 shell에서든 스크립팅 가능), 그리고 **MCP 서버**(Claude Code, Cursor, 그리고 다른 MCP 클라이언트가 같은 연산을 도구로 호출).

### 10.1 Python (high-level API)

`omegaprompt.runtime`의 여덟 개 한-호출 entrypoint, 패키지 수준에서 re-export됨. 각각은 경로나 inline 객체를 받고 Pydantic-modeled 결과를 반환합니다.

```python
from omegaprompt import calibrate, evaluate, diff, report

artifact = calibrate(
    train="train.jsonl",
    test="test.jsonl",
    rubric="rubric.json",
    variants="variants.json",
    target="anthropic",                  # or {"name": "openai", "model": "gpt-4o"}
    judge="openai",                      # a different provider can still share biases
    output="artifact.json",              # opt-in disk write
)
print(artifact.status, artifact.calibrated_fitness)

# Re-score the same config on a fresh dataset (regression check).
result = evaluate(
    dataset="canary.jsonl",
    rubric="rubric.json", variants="variants.json",
    params=artifact,                     # extracts artifact.calibrated_params automatically
    target="anthropic", judge="openai",
)

# Compare two artifacts (CI regression detection).
delta = diff("baseline.json", "candidate.json")
if delta.regressed:
    raise SystemExit("\n".join(delta.regression_reasons))

# Render for a PR description.
print(report("artifact.json"))
```

네 개의 Tier 2 entrypoint — `measure_sensitivity`, `grade`, `preflight`, `classify_traps` — 는 진단 및 응답별 사용 사례를 다룹니다. 전체 표면은 `omegaprompt/runtime.py` docstring을 참고하세요.

짚어둘 만한 세 가지 입력-강제 변환 편의:

- `target`과 `judge`는 문자열(`"anthropic"`), `ProviderSpec` dict(`{"name": ..., "model": ..., "base_url": ...}`), 또는 미리 빌드된 `LLMProvider` 인스턴스를 받습니다. 기본값에는 문자열 형태를; non-default model이나 로컬 endpoint에는 dict 형태를; 이미 caching, retry 등을 구성해 둔 경우엔 인스턴스 형태를 쓰세요.
- Dataset, rubric, variant는 파일시스템 경로나 in-memory Pydantic / dict 인스턴스 중 하나를 받습니다. agent는 보통 dict를, 사람은 보통 경로를 넘깁니다.
- `evaluate()`의 `params=`는 `CalibrationArtifact`를 직접 받습니다. 흔한 "이전 best를 새 dataset에 평가" 흐름은 한 호출입니다.

저빈도 knob(검색 method, unlock-K, held-out gate 임계값, 축 공간)은 flat parameter가 아니라 `tuning=CalibrateTuning(...)` 아래 묶여 있습니다; agent 표면은 최소로 유지되고 power user는 완전한 제어를 유지합니다.

### 10.2 CLI

```bash
# Anthropic target + Anthropic judge, guarded profile.
omegaprompt calibrate examples/sample_dataset.jsonl \
  --rubric examples/rubric_example.json \
  --variants examples/variants_example.json \
  --target-provider anthropic \
  --judge-provider anthropic \
  --profile guarded \
  --output artifact.json

# Cross-vendor (OpenAI target, Anthropic judge).
omegaprompt calibrate train.jsonl \
  --rubric rubric.json --variants variants.json --test test.jsonl \
  --target-provider openai   --target-model gpt-4o \
  --judge-provider anthropic \
  --output artifact.json

# Local target (Ollama) + cloud judge.
omegaprompt calibrate train.jsonl \
  --rubric rubric.json --variants variants.json --test test.jsonl \
  --target-provider ollama \
    --target-base-url http://localhost:11434/v1 \
    --target-model llama3.1:8b \
  --judge-provider openai --judge-model gpt-4o \
  --profile guarded \
  --output artifact.json

# Gemini target + OpenAI judge.
# Configure Gemini access before running.
omegaprompt calibrate examples/sample_dataset.jsonl \
  --rubric examples/rubric_example.json \
  --variants examples/variants_example.json \
  --target-provider gemini \
  --target-model gemini-2.5-flash \
  --judge-provider openai \
  --output artifact.json

# Gemini judge path: explicit expedition profile.
omegaprompt calibrate examples/sample_dataset.jsonl \
  --rubric examples/rubric_example.json \
  --variants examples/variants_example.json \
  --target-provider anthropic \
  --judge-provider gemini \
  --judge-model gemini-2.5-flash \
  --profile expedition \
  --output artifact.json

# Render and diff.
omegaprompt report artifact.json
omegaprompt diff previous.json artifact.json
```

### 10.3 MCP 서버 (Claude Code, Cursor)

MCP 서버는 여덟 개의 runtime entrypoint 전부를 agent-callable 도구로 노출합니다. 입력은 JSON-친화적(경로, dict, primitive)이고; 출력은 dict로 직렬화된 Pydantic model입니다. schema는 타입 힌트에서 자동 도출됩니다.

서버를 돌리세요(stdio가 기본; Claude Code가 서브프로세스로 spawn합니다):

```bash
pip install "omegaprompt[mcp]"
python -m omegaprompt.mcp           # stdio transport (recommended)
python -m omegaprompt.mcp --http    # streamable-http transport
```

Claude Code의 `mcpServers` 구성에 연결하세요:

```json
{
  "mcpServers": {
    "omegaprompt": {
      "command": "python",
      "args": ["-m", "omegaprompt.mcp"]
    }
  }
}
```

서버가 연결되면, agent는 여덟 개 도구 중 어느 것이든 이름으로(`calibrate`, `evaluate`, `report`, `diff`, `measure_sensitivity`, `grade`, `preflight`, `classify_traps`) 문서화된 인자 형태로 호출할 수 있습니다. prompt를 ship하기 전의 전형적인 agent 흐름:

```
classify_traps(...)   →  catch self-agreement bias, small-sample power, etc.
preflight(...)         →  verify provider tiers, surface vendor-vendor warnings
calibrate(...)         →  run the full pipeline; produce a CalibrationArtifact
report(...)            →  render the artifact as Markdown for the user
diff(prev, new)        →  CI regression check on the next iteration
```

MCP 서버는 이 README의 나머지가 문서화하는 기반입니다 — 모든 도구는 runtime entrypoint를 감싸는 얇은 wrapper이고, 그것은 다시 calibration 커널을 감싸는 얇은 wrapper입니다.

표준적인 *언제* — toolkit 안 네 개의 MCP 서버(omegaprompt, antemortem, mini-omega-lock, mini-antemortem-cli, 총 18개 도구)에 걸쳐 어떤 트리거가 어떤 도구 흐름을 발동하는지 — 는 [AGENT_TRIGGERS.md](AGENT_TRIGGERS.md)를 참고하세요. 그 문서는 실제 agent 상황(non-trivial한 코드 변경, prompt PR, production regression 의심, agent가 자기 출력을 자가 검증, 등)을 권장되는 비용-최소화 도구 시퀀스로 매핑합니다.

---

## 11. 풀어본 예시

### 11.1 도구가 잡는 실패 모드 (예시)

학습 점수는 올랐지만 별도 테스트 데이터에서 점수가 떨어져 `max_gap`을 초과했다고 가정합시다. 이 격차만으로도 `FAIL_KC4_GATE`가 나올 수 있습니다. 공유 ID가 없으면 문항별 Pearson 상관은 계산할 수 없습니다. 입력 분포나 채점 기준이 달라졌는지, 적은 사례에 맞춰 후보를 선택했는지 확인하세요. 이 결과를 보고 다른 후보를 고르면 평가 데이터도 선택에 사용한 셈이므로 최종 확인에는 새 사례가 필요합니다.

### 11.2 재현 가능한 reference 실행

`examples/reference/reproduce_reference_artifact.py`는 고정된 로컬 생성기와 채점기로 `omega_lock.run_p1`을 실행합니다. 실제 모델과 네트워크는 필요하지 않습니다.

offline golden harness를 재현하고 검사하려면:

```bash
python examples/reference/reproduce_reference_artifact.py
python tools/reproduce_golden_reference.py --check
omegaprompt check-artifact examples/reference/reference_artifact.json --strict
```

harness는 `examples/reference/golden_manifest.json`을 쓰는데, 그것은 각 case id, 재현 명령, 기대 status, 기대 ship recommendation, 기대 validation mode, 무결성 분류, 정규화된 artifact hash, 그리고 정확한 metric을 표시해도 되는지를 기록합니다. 다루는 것:

- `clean_ok_ship` — deterministic target과 judge stub을 가진 진짜 `omega_lock.run_p1` 경로.
- `fail_kc4_gate` — per-item transfer 상관이 사전 선언 임계값 아래인 paired held-out validation.
- `fail_hard_gates` — BLOCK recommendation을 동반한 hard-gate 실패.
- `provider_degradation` — 명시적 capability degradation과 relaxed safeguard 가시성.
- `diff_regression_candidate` — 개별적으로는 유효하지만 `omegaprompt diff` 아래에서 clean baseline 대비 regression하는 artifact.

clean case에서 진짜 calibration 엔진은 mock되지 않습니다. `omega_lock.run_p1`은 production 검색 로직으로 돌고; 출력이 API 접근 없이 재현 가능하도록 오직 *target*과 *judge* 계층만 deterministic stub입니다. 정확한 값은 손으로 관리하는 README 산문이 아니라 생성된 artifact, golden manifest, 또는 claim ledger에 속합니다.

### 11.3 약한 인프라 구성에서의 preflight + adaptation

두 번째 재현성 스크립트는 일부러 약한 구성 — 작은 dataset, 같은 vendor의 target과 judge, 동질적 variant, 집중된 rubric, 잡음 많은 judge, 신뢰할 수 없는 schema 파싱, 긴 예상 wall time — 에서 preflight와 adaptation 계층을 돌립니다. Deterministic; API 호출 없음.

```bash
python examples/reference/reproduce_preflight_demo.py
# writes examples/reference/reference_preflight_report.json
# writes examples/reference/reference_adaptation_plan.json
```

Analytical findings (trap 일곱 개):

```
[REAL       high   ] self_agreement_bias
    Target and judge are identical: openai/gpt-4o-mini. Judge will share the target's distributional biases.
[REAL       high   ] small_sample_kc4_power
    Test slice has 5 items. Pearson correlation at n=5 has weak statistical power; KC-4 pass/fail may be random.
[NEW        medium ] variants_homogeneous
    All 2 system prompts have near-identical length (21-29 chars); they may be too similar to produce meaningful sensitivity.
[REAL       medium ] rubric_weight_concentration
    Dimension 'accuracy' carries 85% of the rubric weight; judge noise on that single dimension will dominate fitness.
[GHOST      low    ] judge_budget_too_small
[NEW        low    ] empty_reference_with_strict_rubric
[GHOST      low    ] no_held_out_slice
```

Empirical 측정값(adaptation 로직에 먹이는 시뮬레이션 값):

```
judge.consistency           = 0.55
judge.anchoring_usage       = 0.40
endpoint.schema_reliability = 0.67
endpoint.context_margin     = 0.35
perf.projected_wall_time    = 5.2h
perf.noise_floor            = 0.180
```

그 결과 `AdaptationPlan`은 여섯 개의 override에 더해 한-축 sensitivity skip을 담습니다:

| parameter | default | 제안값 | reason |
|---|---|---|---|
| `min_kc4` | 0.5 | 0.6 | empirical noise floor 0.180 requires stronger Pearson |
| `max_gap` | 0.25 | 0.4 | small-sample test slice widens acceptable gap |
| `rescore_count` | 1 | 3 | judge consistency 0.55 < 0.60 — take median of 3 |
| `schema_mode` | strict_schema | json_object | STRICT_SCHEMA reliability 67% below 90% — fallback with post-parse validation |
| `judge_ensemble_shift` | 0.0 | 0.40 | judge consistency 0.55 — raise RuleJudge weight to 40% |
| `unlock_k` | 3 | 2 | projected wall-time 5.2h exceeds 4h — reduce unlock_k |
| `skip_axes` | `[]` | `["system_prompt_variant"]` | variants homogeneous finding |
| `preserves_discipline` | `True` | `True` | invariant never toggled off |

표는 계획의 제안값입니다. `apply_adaptation_plan`은 `min_kc4`를 높이거나 `max_gap`과 `unlock_k`를 낮출 수 있습니다. 따라서 격차 상한이 0.25이면 0.4를 제안해도 실제 상한은 0.25입니다. 재채점, 스키마, 앙상블 제안은 참고용입니다.

---

## 12. 검증

기본 test suite는 `pytest -q`로 돌며 라이브 provider/API 호출 대신 mock된 provider 클라이언트를 씁니다. 정확한 test 개수는 의도적으로 README 산문에서 반복하지 않습니다; static badge row는 별도로 보존되며 consistency checker로 보호됩니다. adapter 테스트는 SDK 클라이언트 대신 `SimpleNamespace`나 `MagicMock`을 쓰고 나가는 요청 payload 형태(model, messages, cache 헤더, `response_format`, reasoning 지시, few-shot 순서)를 단언합니다. sub-tool repository `mini-omega-lock`과 `mini-antemortem-cli`는 각각 probe 실행과 analytical trap 분류를 다루는 자체 test suite를 갖습니다.

| 모듈 | 커버리지 요약 |
|---|---|
| `domain/` | `PromptVariants` / `MetaAxisSpace` / `CalibrationArtifact` / `Dataset` / enum / profile — 필수 필드, 범위 검증, JSON roundtrip, ordinal clamping, compat-key 매핑, `best_params`와 `calibrated_params` 사이의 `model_post_init` 동기화. |
| `core/fitness` | empty / all-pass / partial-fail / all-fail 배치에 걸친 `CompositeFitness`; 리포팅을 위해 per-item 분해가 보존됨. |
| `core/walkforward` | 공유 id 위의 Pearson 상관; zero-variance skip (kc4=None); 격차 산술; 두 임계값 모두에 대한 gate 통과/실패 로직. |
| `core/sensitivity` | Gini-계수 순위; top-K unlock; 엣지 케이스(zero-delta 축, single-point probe). |
| `core/artifact` | 디스크 JSON을 통한 round-trip; load 시 `model_post_init` invariant. |
| `core/profiles` | `policy_for(GUARDED/EXPEDITION)`이 구별되는 기본값을 반환; `relaxed_safeguards_for(...)`가 경계 넘기를 보고. |
| `core/risk` | OK / transfer-gate 실패 / hard-gate 실패 / capability-event 시나리오에 걸친 `assess_run_risk(...)`. |
| `providers/` | factory가 알 수 없는 이름을 거부; `base_url`을 존중; `anthropic` / `openai` / `gemini` / `ollama`를 나열. Anthropic adapter: reasoning 활성 시 freeform이 thinking config와 함께 `messages.create`를 쓰고 OFF면 생략; strict schema는 `messages.parse`를 씀; refusal은 예외; JSON-object 모드는 system-prompt suffix를 추가. OpenAI adapter: `chat.completions.create` / `beta.chat.completions.parse`에서 같은 경로; `reasoning_effort` 거부-재시도가 `CapabilityEvent`를 기록; `prompt_tokens_details.cached_tokens`가 `cache_read_input_tokens`로 정규화; content-filter finish reason은 예외; `parsed` 누락은 예외. Gemini adapter: freeform/json-object/strict-schema 요청 형태, strict-mode no-degrade 규칙, fast-mode JSON fallback과 `CapabilityEvent`, malformed/schema-invalid JSON 실패, 그리고 usage 매핑. `ollama` alias는 tier `tier_3_local`, `supports_llm_judge=False`, `experimental=True`를 보고. |
| `judges/` | `RuleJudge` (no_refusal / non_empty / json_object / regex / 중복-검사 거부 / 누락-검사 예외); `LLMJudge` (strict-schema dispatch, payload 구성, non-`JudgeResult` 응답 예외, strict-mode ship-grade judge 거부); `EnsembleJudge` (rule-first 단락, rule-pass 시 LLM 에스컬레이션, 병합된 gate_results, non-`RuleJudge` 거부). |
| `targets/` | mock된 provider + judge로 end-to-end `PromptTarget`; 범위 밖 입력에 대한 meta-axis 해석과 clamping; 평가 간 usage 누적; `evaluation_history` 보존; latency 측정; degraded-capability 전파. |
| `commands/` | CLI help가 `calibrate` / `report` / `diff` / `check-artifact`를 나열; `--version`이 `omegaprompt`를 표시; `report`가 schema-v2.0 artifact를 렌더링; `diff`가 fitness, cost 비율, latency 비율, 경계 넘기 플립에서 regression을 탐지; `check-artifact`가 network 없는 무결성 검사를 수행. |
| `preflight/` | **Plugin 인터페이스만** — `omegaprompt` 안에는 probe나 classifier 코드가 없음. `contracts`: severity 순서, status enum, `PreflightReport.worst_severity` / `any_real_or_new`, Pydantic `extra="forbid"` 강제; `JudgeQualityMeasurement.consistency`(0..1), `EndpointMeasurement.schema_reliability`(0..1) 경계. `adaptation`: 네 임계값에 걸친 noise-adaptive `min_kc4`; consistency 기반 `rescore_count`; schema-fallback 트리거; wall-time 기반 `unlock_k` 감소; small-sample 수동 검토 승격; variant-skip 축 표시; `apply_adaptation_plan` invariant(`min_kc4`를 결코 약화시키지 않음, `max_gap`을 결코 넓히지 않음, `unlock_k`를 결코 올리지 않음). Sub-tool probe + classifier 구현(각자의 test suite를 가짐)은 `mini-omega-lock`과 `mini-antemortem-cli` repository에 삽니다. |
| `test_calibrate_integration.py` | deterministic in-memory `CalibrableTarget`로 **진짜 `omega_lock.run_p1`을 구동**(search engine에는 mock 없음). artifact의 `calibrated_params`, `neutral_baseline_params`, `walk_forward`, `sensitivity_ranking`이 `P1Result`의 실제 형태와 일치하는지 단언 — 이 테스트가 잡는 regression은 per-module 단위 테스트가 닿을 수 없는, adapter 계층과 search engine 사이의 drift입니다. |

기본 no-network suite는 `uv run pytest -q -m "not live"`(또는 `python -m pytest -q -m "not live"`)로 돌리세요. wall-clock 시간은 첫 import 시의 Pydantic model 컴파일이 지배합니다.

---

## 13. 비교 포지셔닝

| 기존 작업 방식 | 연결 방법 |
|---|---|
| promptfoo 등 단언문 기반 평가 | 검사를 `RuleJudge` 규칙으로 옮기고 문항을 준비합니다. |
| DSPy 등 후보 생성 도구 | 후보 문자열을 `PromptVariants`로 변환한 뒤 설정을 선택합니다. |
| 탐색 스크립트나 대시보드 | 공통 평가 기준과 데이터 분할을 정합니다. 산출물은 `diff`로 비교하고 6장의 비교에는 `PromptTarget` 원본을 수집합니다. |

보정 엔진은 [omega-lock](https://github.com/hibou04-ops/omega-lock)입니다. 외부 도구의 자료는 직접 변환해야 합니다. 평가 기준이나 절차가 다른 점수를 그대로 맞비교할 수는 없습니다.

---

## 14. 제한 사항과 범위 경계

### safety evaluator가 아님

`no_safety_violation`을 hard gate로 선언할 수 있지만, judge는 훈련된 safety classifier가 아니라 rubric으로 채점되는 LLM입니다. 규제되는 safety 평가에는 `omegaprompt`를 전용 safety eval suite(AILuminate, HELM, vendor-specific red-team harness)와 짝지으세요.

### production 텔레메트리의 대체물이 아님

큐레이션된 dataset에서의 offline calibration은 값싼 스크리닝 단계입니다. 비즈니스 metric을 가진 실-트래픽 A/B가 여전히 ground truth입니다. `omegaprompt`는 offline 단계를 원칙 있게 만들 뿐, online 평가를 대체하지 않습니다.

### vendor capability의 벤치마크가 아님

fitness 숫자는 *당신이 구성한 model 위에서 당신의 dataset에 적용한 당신의 rubric*을 반영합니다. 그것은 절대적 model capability의 벤치마크가 아니며 재검증 없이 다른 도메인으로 이식되지 않습니다.

### judge drift는 실재하는 우려

배포 버전이 바뀌면 같은 채점기 이름으로도 점수가 달라질 수 있습니다. 평가할 때 버전을 기록하세요. 6장의 교차 채점은 불일치를 드러낼 수 있지만 두 채점기가 같은 오류를 낼 수도 있습니다.

### 비용이 사소하지 않음

후보 조합 수와 평가당 문항 수를 먼저 세고 응답 생성, 채점, 재시도, 이후 교차 채점 비용을 더하세요. 단가와 토큰 수는 제공자와 과제에 따라 달라집니다.

### 모든 provider가 ship-grade judge는 아님

strict mode는 정책상 judge 자리에서 로컬 provider를 막습니다. Gemini는 구현되어 있고 `JudgeResult`를 검증할 수 있지만, 이 adapter에서 strict-mode judge로 ship-grade로 표시되지 않습니다. target으로는 자유롭게 쓰고; judge로는 fast mode에서 쓰거나, 독립적 도메인 검증과 의도적인 capability 정책 변경 뒤에 쓰세요.

---

## 15. 로드맵

**2.3.0에 포함된 기능**
- 저장된 두 평가의 선택형 비교, 교차 채점, 오류 한도를 반영한 이진 판정이 추가됐습니다. [6.4절](#64-저장된-평가-비교)을 참고하세요.

**Shipped (v1.0)**
- Provider-neutral meta-axes (`reasoning_profile`, `output_budget_bucket`, `response_schema_mode`, `tool_policy_variant`).
- 통합 `LLMProvider.call(ProviderRequest) -> ProviderResponse` + `capabilities()` 계약.
- `ExecutionProfile` (strict mode / fast mode) + 구조적 위험 보고.
- `CalibrationArtifact` schema v2.0 (neutral baseline 대 calibrated, capability event, boundary warning, ship recommendation).
- `RuleJudge` / `LLMJudge` / `EnsembleJudge`.
- Native `gemini` adapter + `ollama` / `local` / `vllm` / `llama_cpp` 로컬 adapter 패밀리.
- CLI: `calibrate` / `report` / `diff` / `check-artifact`. Backward-compat `omegacal` alias.
- 진짜 `omega_lock.run_p1`에 대한 integration 테스트.

**Planned: judge trust + tooling depth**
- Multi-judge validation 패턴: top-K에 걸친 `judge_v1` + `judge_v2`; 불일치를 일급 신뢰 신호로.
- 실행 전 비용 추정을 동반한 `--dry-run`.
- 추가 rule-gate predicate(언어 탐지, 길이 경계, 제공된 JSON Schema에 대한 schema 검증).

**Planned: ecosystem**
- 벤치마크 harness: 다중 (task × rubric × seed) scorecard.
- `omegaprompt diff`를 통한 CI regression gating용 GitHub Action.
- Native HuggingFace Inference adapter.

**Explicitly out of scope**
- 호스팅된 대시보드, DB 기반 히스토리, 멀티테넌트 서비스. `omegaprompt`는 로컬 개발자 도구입니다. 로컬로 유지하세요.

전체 changelog: [CHANGELOG.md](CHANGELOG.md).

---

## 16. 선행 연구와 크레딧

- **사전 선언 gate를 가진 train / test split.** overfitting에 대한 토대가 되는 ML 방어책으로, 모든 학부 커리큘럼에 문서화되어 있습니다. 여기서의 구체적 구현(Pearson 순위 상관 임계값, 사전 선언되고 수정 불가)이 held-out transfer gate입니다 — `omega-lock` 엔진이 내부적으로 `KC-4`라 부르는 kill criterion.
- **LLM-as-judge.** *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*(Zheng et al., 2023)에서 형식화된 패턴. `omegaprompt`는 이 패턴을 SDK 경계에서의 schema 강제(각 vendor의 native parse 경로를 통한 Pydantic)와 함께 구현해서, malformed judge 응답이 fitness를 오염시키기 전에 예외를 던지게 합니다.
- **사전 선언한 held-out 기준.** 평가 규칙: *실행 전에 선언된 kill criteria는 실행 후에 완화될 수 없다.* 여기서는 `--max-gap`과 `--min-kc4`가 점수를 들여다본 뒤 소급적으로 튜닝되는 게 아니라 구성에서 강제되어야 한다는 주장을 위해 쓰입니다.
- **Sensitivity 기반 coordinate descent.** stress 측정과 top-K unlock은 `omega-lock`(v0.3.0)이 도입한 parameter-calibration 원시 요소로, 일반 ML parameter calibration에 사용되며 여기서는 prompt 구성으로 재사용합니다.
- **Antemortem 원칙.** 이 프로젝트가 설계되고 빌드된 pre-implementation reconnaissance 방법론. 모든 non-trivial한 변경은 첫 키 입력 전에 [`antemortem-cli`](https://github.com/hibou04-ops/antemortem-cli)를 거칩니다. [방법론 repository](https://github.com/hibou04-ops/Antemortem)의 사례 연구가 이 코드베이스에 대한 recon을 기록합니다.

이름: *omega-lock*(parameter calibration) → *omegaprompt*(prompt calibration). 두 패키지는 명시적인 검증 경계를 제공합니다. `omega-lock`은 선언된 held-out 기준이 실패하면 `KC-4 FAIL`을 기록합니다. `omegaprompt`는 같은 방어책을 한 계층 위에 적용한 것이고, sub-tool `mini-omega-lock` / `mini-antemortem-cli`는 그 패턴을 preflight 측정으로 확장합니다.

---

## Troubleshooting

### `omegaprompt calibrate`가 "Incorrect API key" / 401을 반환

provider SDK가 key를 받았지만, 그 key가 유효하지 않았습니다. 흔한 두 경우:

- **만료되었거나 폐기된 key.** 발급 대시보드(Anthropic / OpenAI / Google AI Studio)를 확인하세요. 회전하고 다시 export하세요.
- **잘못된 env var.** 각 provider는 자기만의 변수를 읽습니다. CLI는 vendor 간에 *폴백하지 않습니다*:

  | Provider | 허용되는 env var |
  |---|---|
  | `anthropic` | `ANTHROPIC_API_KEY` |
  | `openai` | `OPENAI_API_KEY` |
  | `gemini` | `GEMINI_API_KEY` **또는** `GOOGLE_API_KEY` (먼저 비어 있지 않은 것이 이김) |
  | `local` / `ollama` / `vllm` / `llama_cpp` | 필요 없음 (`--base-url` 사용) |

  `OPENAI_API_KEY`를 설정해도 `--target-provider gemini`를 인증하지 않습니다. `GEMINI_API_KEY`를 설정해도 `--target-provider openai`를 인증하지 않습니다.

### "ProviderError: Gemini API key is required for provider='gemini'"

`GEMINI_API_KEY`도 `GOOGLE_API_KEY`도 설정되지 않았습니다. <https://aistudio.google.com/apikey>에서 무료 tier key를 받은 다음:

```bash
export GEMINI_API_KEY=AIza...
```

### API 예산을 쓰기 전에 어떻게 sanity-check 하나요?

deterministic smoke test를 돌리세요 — key 없음, network 없음:

```bash
python examples/reference/reproduce_reference_artifact.py
omegaprompt report examples/reference/reference_artifact.json
```

이것은 provider를 결코 건드리지 않고 calibration 커널 + judge + artifact 직렬화를 end-to-end로 돌립니다. 이게 실패하면 설치가 깨진 것이고; 통과하면 다음으로 테스트할 것은 provider입니다.

provider당 단일 라이브 호출(가능한 가장 적은 지출)을 위해서는 `ProviderRequest`를 직접 구성하세요:

```python
from omegaprompt.providers.factory import make_provider
from omegaprompt.providers.base import ProviderRequest

req = ProviderRequest(system_prompt="Be brief.", user_message="Say OK.")
for name in ("anthropic", "openai", "gemini"):
    try:
        resp = make_provider(name).call(req)
        print(name, "OK", resp.usage)
    except Exception as e:
        print(name, "FAIL", e)
```

여기서의 401은 key 문제이고; `ImportError`는 누락된 선택적 vendor SDK(`pip install "omegaprompt[anthropic]"` 등)이며; 성공적 호출은 provider 경로가 건강하고 eval을 진행해도 됨을 확인합니다.

### Gemini 호출은 되는데 strict mode에서 `LLMJudge`가 거부함

설계상 그렇습니다. Gemini는 `ship_grade_judge=False`입니다. strict mode에서 judge tier 검사는, ship recommendation이 검증되지 않은 judge에 기대는 artifact를 만드는 대신 빠르게 실패합니다. 두 가지 진행 방법:

- Gemini를 **target**으로, Anthropic / OpenAI를 **judge**로 쓰세요(cross-vendor는 여전히 strict mode를 만족합니다).
- `--profile expedition` 아래 돌리세요. 실패하는 대신 `RelaxedSafeguard`를 기록합니다 — artifact는 완화된 경계를 반영하고 하류의 `diff`가 그것을 드러냅니다.

forking된 adapter에서 `ship_grade_judge=True`로 뒤집기 전에 독립적으로 검증하세요.

---

## 신뢰 및 toolkit 문서

신뢰 관련 세부는 README 산문이 source-backed로 유지되도록 집중된 문서들에 삽니다:

- [Trust model](docs/trust-model.md) — `CalibrationArtifact`가 무엇을 증명하고 무엇을 증명하지 않는지, train/test 원칙, held-out transfer-gate 한계, offline 대 live 근거, no-live-provider 기본 CI 규칙, MCP 선택 경계, 그리고 diff regression 사용.
- [Toolkit positioning](docs/toolkit-positioning.md) — `omegaprompt` 대 `omega-lock`, `antemortem-cli`, 선택적 `mini-*` preflight plugin, `omegacal` 호환 alias, 그리고 no-dashboard/no-web-app 범위.
- [Provider capabilities](docs/provider-capabilities.md) — 코드와 계약 테스트에 묶인 adapter capability 주장.
- [Profiles and risk boundaries](docs/profiles-and-risk-boundaries.md) — strict mode 대 fast mode 동작과 validation-mode 해석.

정확한 public claim은 여전히 claim ledger와 deterministic artifact가 관장합니다.

---

## 부록 A: 데이터 계약

Pydantic v2 model, 명시되지 않은 한 `extra="forbid"`.

```python
# domain/dataset.py

class DatasetItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    input: str
    reference: str | None = None
    metadata: dict = {}

class Dataset(BaseModel):
    items: list[DatasetItem]
    @classmethod
    def from_jsonl(cls, path) -> Dataset: ...


# domain/params.py

class PromptVariants(BaseModel):
    system_prompts: list[str]                        # non-empty
    few_shot_examples: list[dict[str, str]] = []     # {input, output}

class MetaAxisSpace(BaseModel):
    system_prompt_idx_max: int                        # ge=0
    few_shot_min: int = 0
    few_shot_max: int = 3                             # >= few_shot_min
    reasoning_profiles:   list[ReasoningProfile]     # non-empty
    output_budgets:       list[OutputBudgetBucket]   # non-empty
    response_schema_modes: list[ResponseSchemaMode]  # non-empty
    tool_policy_variants: list[ToolPolicyVariant]    # non-empty

class ResolvedPromptParams(BaseModel):
    system_prompt_variant: int
    few_shot_count: int
    reasoning_profile: ReasoningProfile = STANDARD
    output_budget_bucket: OutputBudgetBucket = MEDIUM
    response_schema_mode: ResponseSchemaMode = FREEFORM
    tool_policy_variant: ToolPolicyVariant = NO_TOOLS


# domain/judge.py

class Dimension(BaseModel):
    name: str
    description: str
    weight: float                                    # ge=0
    scale: tuple[int, int] = (1, 5)                  # hi > lo

class HardGate(BaseModel):
    name: str
    description: str
    evaluator: Literal["judge", "rule", "post"] = "judge"

class JudgeRubric(BaseModel):
    dimensions: list[Dimension]                      # min_length=1, unique names, sum(weight) > 0
    hard_gates: list[HardGate] = []                  # unique names

class JudgeResult(BaseModel):
    scores: dict[str, int]                           # keyed by dimension name
    gate_results: dict[str, bool] = {}               # keyed by gate name
    notes: str = ""


# domain/profiles.py

class ExecutionProfile(str, Enum):
    GUARDED = "guarded"
    EXPEDITION = "expedition"

class ShipRecommendation(str, Enum):
    SHIP = "ship"
    HOLD = "hold"
    EXPERIMENT = "experiment"
    BLOCK = "block"

class RiskCategory(str, Enum): ...
class BoundaryWarning(BaseModel): ...
class RelaxedSafeguard(BaseModel): ...


# providers/base.py

class CapabilityTier(str, Enum):
    CORE = "tier_1_core_parity"
    CLOUD = "tier_2_cloud_grade"
    LOCAL = "tier_3_local"

class CapabilityEvent(BaseModel):
    capability: str
    requested: str
    applied: str
    reason: str
    user_visible_note: str
    affects_guarded_boundary: bool = True

class ProviderCapabilities(BaseModel):
    provider: str
    tier: CapabilityTier
    supports_strict_schema: bool = False
    supports_json_object: bool = False
    supports_reasoning_profiles: bool = False
    supports_usage_accounting: bool = True
    supports_llm_judge: bool = False
    ship_grade_judge: bool = False
    supports_tools: bool = False
    experimental: bool = False
    placeholder: bool = False
    notes: list[str] = []

class ProviderRequest(BaseModel):
    system_prompt: str
    user_message: str
    few_shots: list[dict[str, str]] = []
    reasoning_profile: ReasoningProfile = STANDARD
    output_budget_bucket: OutputBudgetBucket = MEDIUM
    response_schema_mode: ResponseSchemaMode = FREEFORM
    tool_policy_variant: ToolPolicyVariant = NO_TOOLS
    execution_profile: ExecutionProfile = GUARDED
    output_schema: type[BaseModel] | None = None     # required when STRICT_SCHEMA

class ProviderResponse(BaseModel):
    text: str = ""
    parsed: BaseModel | None = None
    usage: dict[str, int] = {}
    finish_reason: str | None = None
    latency_ms: float = 0.0
    degraded_capabilities: list[CapabilityEvent] = []
    capability_notes: list[str] = []


# domain/result.py

class EvalItemResult(BaseModel):
    item_id: str
    params: dict
    raw_output: str
    judge: JudgeResult
    token_usage: dict[str, int] = {}
    latency_ms: float = 0.0
    degraded_capabilities: list[CapabilityEvent] = []
    boundary_warnings: list[BoundaryWarning] = []

class EvalResult(BaseModel):
    params: dict
    resolved_params: dict = {}
    item_results: list[EvalItemResult]
    fitness: float
    n_trials: int
    hard_gate_pass_rate: float = 0.0
    usage_summary: dict[str, int] = {}
    latency_ms: float = 0.0
    estimated_cost_units: float = 0.0
    degraded_capabilities: list[CapabilityEvent] = []
    boundary_warnings: list[BoundaryWarning] = []
    within_guarded_boundaries: bool = True
    ship_recommendation: ShipRecommendation = HOLD
    metadata: dict = {}

class WalkForwardResult(BaseModel):
    train_best_fitness: float
    test_fitness: float
    generalization_gap: float
    kc4_correlation: float | None
    passed: bool

class CalibrationArtifact(BaseModel):
    schema_version: str = "2.0"
    engine_name: str = "omegaprompt"
    method: str
    unlock_k: int                                    # ge=0
    selected_profile: ExecutionProfile = GUARDED
    neutral_baseline_params: dict = {}
    calibrated_params: dict = {}
    neutral_fitness: float = 0.0
    calibrated_fitness: float = 0.0
    uplift_absolute: float = 0.0
    uplift_percent: float = 0.0
    quality_per_cost_neutral: float = 0.0
    quality_per_cost_best: float = 0.0
    quality_per_latency_neutral: float = 0.0
    quality_per_latency_best: float = 0.0
    boundary_warnings: list[BoundaryWarning] = []
    degraded_capabilities: list[CapabilityEvent] = []
    ship_recommendation: ShipRecommendation = HOLD
    stayed_within_guarded_boundaries: bool = True
    additional_uplift_from_boundary_crossing: float = 0.0
    relaxed_safeguards: list[RelaxedSafeguard] = []
    guarded_boundary_crossed: bool = False
    cost_basis: str = "normalized_token_units"
    best_params: dict                                # kept for v1.x compat
    best_fitness: float
    walk_forward: WalkForwardResult | None = None
    hard_gate_pass_rate: float                       # 0..1
    sensitivity_ranking: list[dict] = []
    n_candidates_evaluated: int
    total_api_calls: int
    usage_summary: dict[str, int] = {}
    latency_summary_ms: dict[str, float] = {}
    target_provider: str | None = None
    target_model: str | None = None
    judge_provider: str | None = None
    judge_model: str | None = None
    target_capabilities: ProviderCapabilities | None = None
    judge_capabilities: ProviderCapabilities | None = None
    status: str = "OK"                               # OK / FAIL_KC4_GATE / FAIL_HARD_GATES / FAIL_NO_CANDIDATES
    rationale: str = ""
```

`ResolvedPromptParams`와 `ProviderRequest`는 v1.0 축 이름(`system_prompt_idx`, `output_budget`, `tool_policy`)을 받아 v1.1+ canonical 이름(`system_prompt_variant`, `output_budget_bucket`, `tool_policy_variant`)으로 다시 쓰는 `@model_validator(mode="before")` compat 매핑을 가집니다. 읽기 측의 `@property` accessor가 어느 이름이든 쓸 수 있게 합니다.

---

## 부록 B: meta-axis → vendor-parameter 매핑

adapter 구현에서 발췌한 canonical 번역 표.

| Meta-axis value | Anthropic | OpenAI / compatible | Gemini | Local (Ollama / vLLM / llama.cpp) |
|---|---|---|---|---|
| `reasoning_profile = OFF` | no `thinking` block | no `reasoning_effort` | model default | system prompt unchanged |
| `reasoning_profile = LIGHT` | `thinking={type:adaptive}` + `effort: low` | `reasoning_effort: low` (if supported) | model default + `CapabilityEvent` | system-prompt suffix: "think briefly" |
| `reasoning_profile = STANDARD` | `thinking={type:adaptive}` + `effort: medium` | `reasoning_effort: medium` | model default | system-prompt suffix: "think step by step" |
| `reasoning_profile = DEEP` | `thinking={type:adaptive}` + `effort: high` | `reasoning_effort: high` | model default + `CapabilityEvent` | system-prompt suffix: "think carefully step by step" |
| `output_budget_bucket = SMALL` | `max_tokens=1024` | `max_tokens=1024` | `max_output_tokens=1024` | `max_tokens=1024` |
| `output_budget_bucket = MEDIUM` | `max_tokens=4096` | `max_tokens=4096` | `max_output_tokens=4096` | `max_tokens=4096` |
| `output_budget_bucket = LARGE` | `max_tokens=16000` | `max_tokens=16000` | `max_output_tokens=16000` | `max_tokens=16000` |
| `response_schema_mode = FREEFORM` | `messages.create` | `chat.completions.create` | `generate_content` | `chat.completions.create` |
| `response_schema_mode = JSON_OBJECT` | `messages.create` + system-prompt JSON suffix | `response_format={type:json_object}` | `response_mime_type=application/json` + JSON suffix | best-effort system-prompt instruction |
| `response_schema_mode = STRICT_SCHEMA` | `messages.parse(output_format=T)` | `beta.chat.completions.parse(response_format=T)` | `response_schema=T` + local Pydantic validation; if unavailable, fast-mode-only JSON fallback | not supported; strict mode raises |
| `tool_policy_variant = NO_TOOLS` | no `tools` argument | no `tools` argument | no `tools` argument | no `tools` argument |
| `tool_policy_variant = TOOL_OPTIONAL` | `tools=[...]`, no `tool_choice` | `tools=[...], tool_choice="auto"` | not mapped | adapter-specific |
| `tool_policy_variant = TOOL_REQUIRED` | `tools=[...], tool_choice={type:"any"}` | `tools=[...], tool_choice="required"` | not mapped | adapter-specific |

"not supported"나 "best-effort"라고 읽히는 셀은 런타임에 `CapabilityEvent`를 방출하고, strict mode에서는 execution profile 정책에 따라 실행을 막을 수 있습니다.

---

## 부록 C: invariant

다음 속성들은 구조적으로 성립하며 Pydantic schema 계층이나 전용 테스트에서 강제됩니다. 그것들은 리뷰어가 구현을 읽지 않고도 의지할 수 있는 "정리(theorem)"입니다.

1. **클라이언트 측 schema regex 없음.** `STRICT_SCHEMA` 모드는 provider의 가장 강한 구조화 경로(Anthropic의 `messages.parse`, OpenAI의 `beta.chat.completions.parse`, 가능하면 Gemini의 `response_schema`)로 dispatch합니다. JSON-object에 로컬 Pydantic 검증을 더한 fallback은 명시적이며 fast-mode 전용입니다. malformed 구조화 응답은 calibration 루프가 보기 전에 예외를 던집니다.
2. **Hard-gate fitness collapse (하드 게이트 fitness 붕괴).** 어떤 `(item, params)` 쌍이든, 어떤 `hard_gate`라도 `False`를 반환하면 그 item의 `CompositeFitness` 기여는 `0.0`입니다. soft penalty도, 부분 점수도 없습니다.
3. **Held-out 임계값 불변성.** `--max-gap`과 `--min-kc4`는 실행 시작 시 한 번 해석되어 artifact에 기록되는 CLI 인자입니다. 실행 도중 그것들을 수정할 API 표면이 없습니다.
4. **Capability-event 전파.** `ProviderResponse.degraded_capabilities`에서 방출된 모든 `CapabilityEvent`는 `EvalItemResult` → `EvalResult` → `CalibrationArtifact.degraded_capabilities`로 변경 없이 위로 흐릅니다. adapter는 조용히 degrade할 수 없습니다.
5. **strict mode의 ship-grade judge 검사.** strict mode(`ExecutionProfile.GUARDED`) 아래서, `provider.capabilities().supports_llm_judge`가 `False`이면 `LLMJudge.score`는 `JudgeError`를 던집니다. 암묵적 면제 없음.
6. **Deterministic한 결정 도출.** `ship_recommendation`, `status`, `stayed_within_guarded_boundaries`, `guarded_boundary_crossed`는 artifact 필드와 profile 정책의 순수 함수로 계산됩니다. 같은 입력, 같은 출력.
7. **Backward-compat key 재작성은 무손실.** `ProviderRequest`와 `ResolvedPromptParams`는 레거시 key(`system_prompt_idx`, `output_budget`, `tool_policy`)를 canonical 이름으로 다시 쓰는 `@model_validator(mode="before")`를 통해 받습니다. 읽기 측의 `@property` accessor가 두 이름을 모두 보존합니다.
8. **`neutral_baseline_params`와 `calibrated_params`는 `best_params`와 결코 모순되지 않음.** `CalibrationArtifact.model_post_init`은 한쪽이 없을 때 `best_params ↔ calibrated_params`와 `best_fitness ↔ calibrated_fitness`를 동기화하므로, 하류 소비자는 존재 검사 없이 어느 쌍이든 읽을 수 있습니다.
9. **동일 입력에서의 실행 간 artifact JSON 안정.** §11.2의 재현성 스크립트가 이것을 경험적으로 입증하고; `tests/test_calibrate_integration.py`의 integration 테스트가 CI에서 강제합니다.
10. **Adaptation은 원칙을 강화만 함.** `apply_adaptation_plan`은 `max(default_min_kc4, plan_override)`, `min(default_max_gap, plan_override)`, `min(default_unlock_k, plan_override)`를 씁니다. tolerance를 넓히려는 plan은 호출자의 구성으로 clip됩니다. §5.8과 부록 D 참고.

---

## 부록 D: AdaptationPlan 계약

```python
class ParameterOverride(BaseModel):
    parameter: str
    default: Any
    applied: Any
    reason: str

class AdaptationPlan(BaseModel):
    # Walk-forward gate
    min_kc4_override: float | None = None          # never lower than caller default
    max_gap_override: float | None = None          # never higher than caller default

    # Search
    unlock_k_override: int | None = None           # never larger than caller default
    skip_axes: list[str] = []                      # axes pre-excluded from sensitivity

    # Evaluation
    rescore_count: int = 1                         # N-judge median when consistency low
    rubric_weight_overrides: dict[str, float] = {} # zero out unreliable dims only
    schema_mode_fallback: ResponseSchemaMode | None = None   # STRICT -> JSON_OBJECT only
    judge_ensemble_shift: float | None = None      # extra weight toward RuleJudge

    # Scheduling
    candidate_budget_cap: int | None = None
    dataset_reorder_for_cache: bool = False

    # Audit
    overrides: list[ParameterOverride] = []        # itemised reason trail
    rationale: list[str] = []                      # human-readable summary
    preserves_discipline: bool = True              # must be True by construction
```

### 도출 규칙 (deterministic)

같은 `PreflightReport`가 들어가면 → 같은 `AdaptationPlan`이 나옵니다. 규칙은 `omegaprompt.preflight.adaptation.derive_adaptation_plan`에 담겨 있고 noise 수준, consistency 수준, schema-reliability 수준, wall-time 예측, 그리고 analytical-finding 조합에 걸쳐 단위 테스트됩니다.

### 적용 규칙 (invariant 보존)

```python
def apply_adaptation_plan(
    plan: AdaptationPlan,
    *,
    min_kc4: float,
    max_gap: float,
    unlock_k: int,
) -> tuple[float, float, int]:
    applied_kc4   = max(min_kc4,  plan.min_kc4_override  or min_kc4)
    applied_gap   = min(max_gap,  plan.max_gap_override  or max_gap)
    applied_unlock = min(unlock_k, plan.unlock_k_override or unlock_k)
    return applied_kc4, applied_gap, applied_unlock
```

세 clipping 규칙은 하나의 원리를 인코딩합니다: **AdaptationPlan은 조일 수는 있어도 결코 풀 수 없다**. `min_kc4`를 0.6에서 0.4로 낮추려는 악의적이거나 버그 있는 plan은 조용히 0.6으로 clip됩니다 — 호출자의 엄격함이 이깁니다.

### Audit trail

모든 override는 자신의 `parameter`, `default`, `applied`, `reason`을 담습니다. plan의 `rationale`은 사람이 읽는 한 줄짜리들의 free-form 리스트입니다. 둘 다 `CalibrationArtifact`로 직렬화되므로, 실행 6개월 뒤에 artifact를 읽는 리뷰어가 어떤 parameter가 쓰였는지뿐 아니라 *왜* 기본값에서 벗어났는지도 볼 수 있습니다.

### Sub-unit 경계

`omegaprompt.preflight`는 **계약 + adaptation 로직만** 제공합니다. probe 실행(`mini-omega-lock`)과 analytical 분류(`mini-antemortem-cli`)는 이 계약에 의존하는 별도의 repository / PyPI 패키지에 삽니다. 외부 sub-tool은 `derive_adaptation_plan`이 그것을 메인 파이프라인이 소비하는 `AdaptationPlan`으로 바꾸게 하려면, :mod:`omegaprompt.preflight.contracts`를 따르는 `PreflightReport`를 방출하기만 하면 됩니다. 단독 사용자는 아무것도 추가로 설치하지 않습니다; 그들에게 preflight 인터페이스는 no-op 표면입니다.

---

## 인용

짧은 형식:

```
omegaprompt v2.3.0 — provider-neutral prompt calibration engine.
https://github.com/hibou04-ops/omegaprompt, 2026.
```

BibTeX:

```bibtex
@software{omegaprompt_2026,
  author  = {hibou04-ops},
  title   = {{omegaprompt}: Provider-neutral prompt calibration engine
             with sensitivity-ranked meta-axes, walk-forward ship gates,
             and structural capability reporting},
  version = {2.3.0},
  year    = {2026},
  url     = {https://github.com/hibou04-ops/omegaprompt}
}

@software{omegalock_2026,
  author  = {hibou04-ops},
  title   = {{omega-lock}: Sensitivity-driven coordinate-descent
             calibration framework with walk-forward validation and
             pre-declared kill criteria},
  version = {0.3.0},
  year    = {2026},
  url     = {https://github.com/hibou04-ops/omega-lock}
}

@software{antemortem_2026,
  author  = {hibou04-ops},
  title   = {{Antemortem}: AI-assisted pre-implementation reconnaissance
             for software changes with disk-verified citations},
  version = {0.1.1},
  year    = {2026},
  url     = {https://github.com/hibou04-ops/Antemortem}
}
```

---

## License

Apache 2.0. [LICENSE](LICENSE)를 참고하세요.

**License 히스토리.** 버전 1.1.0 이하의 PyPI 배포판은 MIT `LICENSE` 파일과 함께 ship되었습니다. repository는 1.1.0과 1.2.0 PyPI 업로드 사이에 Apache 2.0으로 relicense되었습니다; 1.2.0(2026-04-27)과 그 이후 모든 버전은 Apache 2.0으로 ship됩니다. 1.1.0 이하를 설치한 누구든 그 사본에 대해 MIT license를 보유합니다 — license 변경은 소급 적용되지 않습니다.

## Colophon

혼자 설계하고, 구현하고, ship했습니다. `omega-lock` 위의 adapter 계층; calibration-engine 재구현 0. 모든 non-trivial한 변경은 `antemortem-cli`의 recon 원칙을 통해 사전 작성됩니다. 테스트는 offline으로 돌고; CI에 라이브 API 호출이 없습니다.

2.2.0 runtime split contract: explicit paired mode requires matching ID sets and identical input/reference content on at least three cases; explicit disjoint mode rejects overlapping IDs or exact duplicate input content before provider calls. Historical auto mode is retained and does not establish independence.
