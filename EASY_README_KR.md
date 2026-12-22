# omegaprompt — 빠른 시작

> 이전 2.2.2의 MCP transport 전 engine 초기화 수정을 포함합니다. 내부 cold-import 원인은 UNKNOWN입니다.

> **2.2.1 (2026-10-28): 부분 축의 중립값 교정.** reasoning/budget 중립값은 설정 목록에서 STANDARD/MEDIUM의 위치를 사용하며, 없으면 첫 허용값을 사용합니다. 공개 2.2.0에서 기본 STANDARD가 DEEP으로 해석되거나 유효한 단일값 목록이 실패하던 결함을 교정했습니다. 새 실행의 기준 점수·비용·선택 결과는 달라질 수 있으며 기존 artifact는 보존합니다. [재현과 호환성](docs/release/2.2.1.md).

optimizer의 원시 정수는 설정한 `MetaAxisSpace` 목록의 인덱스입니다. 전역 `REASONING_ORDINALS`/`OUTPUT_BUDGET_ORDINALS` helper 값과 혼동하지 마세요.

> **2.2.0 (2026-10-28): 평가 무결성과 대기 작업 상한.** 데이터·rubric·variants 등 평가 컨텍스트 변경 시 캐시를 무효화합니다. `PromptTarget.evaluate(..., use_cache=False)`는 실제 재측정이며 캐시 재생은 독립 관측으로 세지 않습니다. 병렬 대기 결과는 `max_workers`개 이하이고 입력 순서를 보존합니다. 실패한 target/judge 시도와 반환된 usage도 누적 계측하며 부분 성공은 캐시하지 않습니다. 명시적 disjoint 모드는 ID 중복을 입력 오류로 처리합니다. [검증 근거와 이행 안내](docs/release/2.2.0.md).


> 짧은 버전입니다. 전체 README가 부담스러웠던 분들을 위한 문서예요.

[![PyPI](https://img.shields.io/pypi/v/omegaprompt?color=blue&label=pypi&cacheSeconds=3600)](https://pypi.org/project/omegaprompt/)

전체 문서: [README.md](https://github.com/hibou04-ops/omegaprompt/blob/main/README.md) · English Easy: [EASY_README.md](https://github.com/hibou04-ops/omegaprompt/blob/main/EASY_README.md) · 한국어 Full: [README_KR.md](https://github.com/hibou04-ops/omegaprompt/blob/main/README.ko.md)

---

## v2.3.0 — 새 답으로 바꿔도 될까요?

답이 바뀐 두 문항에서 후보가 모두 이겼다고 해 봅시다. 한 문항만 거꾸로 채점했어도 한 승리가 패배로 바뀌어 동점이 됩니다. 새 Python 비교 기능으로 추가 채점에 비용을 쓰기 전에 이런 경우를 구분할 수 있습니다.

2.3.0 설치 후 소스 폴더에서 아래 명령을 실행하세요. [예제](https://github.com/hibou04-ops/omegaprompt/blob/main/examples/evidence_comparison.py)는 합성 데이터만 쓰며 네트워크 연결이 필요 없습니다.

```bash
python examples/evidence_comparison.py
```

- **`SWITCH`**는 이 문항들에서 후보가 선택한 기준을 충족했다는 뜻입니다. 예제에서는 세 번 이기면 한 번 뒤집혀도 한 승리가 남습니다.
- **`DEFER`**는 판정 보류입니다. 두 번 이긴 경우에는 동점 가능성이 있어 추가 채점을 시작하지 않습니다. 예제에서는 미리 고정한 산술 정답표로 재검사합니다.
- **`KEEP`**이면 저장 점수가 충분히 오르지 않아 기존 설정을 유지합니다. **`BLOCK`**이면 후보가 필수 게이트를 통과하지 못했습니다.

### 어떤 비교를 고를까요?

| 확인하려는 내용 | 사용할 함수 |
|---|---|
| 기록한 점수가 채점 결과와 맞는가? | `replay_scores`로 한쪽을 재계산합니다. `compare_saved`는 핀이 있는 두 기록을 추가 호출 없이 비교합니다. |
| 두 채점기가 동의하는가? | `compare_crossed`는 정확한 점수 일치를, `compare_margin`은 각 채점기에서 충분히 개선됐는지를 봅니다. |
| 정답이 늘었는가? | 전체 정답 목록은 `bind_anchors`와 `compare_anchored`, 실제 두 답의 정오 판정은 `bind_verdicts`와 `compare_verified`를 씁니다. 둘 다 점수 차이 기준도 적용합니다. |
| 문체보다 정확성이 중요한가? | `bind_objective`로 하락을 허용할 차원을 정합니다. `compare_objective`는 `KEEP`을 재검토할 때도 나머지 차원과 모든 필수 게이트를 보호합니다. |
| 근거가 애매한가? | `truth_unknown` 뒤에는 `recheck_step`으로 독립적인 무오류 검사를 계획합니다. `bind_intersection`과 `compare_intersection`은 변경 행 오류가 각각 최대 하나인 완전한 두 표를 함께 씁니다. |

파일 없이도 실행해 볼 수 있습니다. 각 쌍은 기존 답과 새 답의 정오를 나타내며 반환값은 정답 수가 얼마나 늘 수 있는지 보여 주는 하한과 상한입니다.

```python
from omegaprompt.core.judge_verdicts import verdict_bounds

win = (False, True)
assert verdict_bounds([win, win], max_bad_rows=1) == (0, 2)
assert verdict_bounds([win, win, win], max_bad_rows=1) == (1, 3)
```

**답을 수집하기 전에** 규칙, 허용 오류, 최소 개선 폭을 정하세요. `PromptTarget`과 `LLMJudge` 조합에서는 양쪽의 설정을 `capture_context`로 각각 기록합니다. JSON 원문을 저장하고 `bind_evaluation`이 만든 핀은 따로 보관하세요. 핀은 기록이 달라졌는지 확인할 뿐 두 채점기가 같은 오답표를 썼는지는 알아낼 수 없습니다. 출처나 오류 한도, 원본을 믿기 어렵다면 보류하세요.

분모에는 바뀌지 않은 문항도 넣습니다. 답이 달라진 문항이 `D`개라면 비교 한 번에 `max_scores`를 최소 `2 * D`로 정하세요. `extra_scores`는 실패를 포함한 채점 시도 횟수입니다. 탈락이 확실하면 일찍 멈출 수 있지만 마지막에 탈락하면 예산을 전부 쓸 수 있습니다. 원격 채점에는 입력과 응답이 전송되고 요금이 발생할 수 있으므로 먼저 권한을 확인하세요.

**2.2.8에서 옮길 때** 기존 보정 절차, CLI, MCP, 산출물 파일은 그대로 사용합니다. 비교는 선택 사항입니다. 게이트에는 실제 불리언, 교집합 설정에는 일반 `dict`를 쓰세요. 원래 핀이 없으면 새로 평가합니다. 유리한 비교 결과로 실패한 검사를 덮어쓰지 마세요. [Python 안내](https://github.com/hibou04-ops/omegaprompt/blob/main/README.ko.md#64-저장된-평가-비교)와 [릴리스 노트](https://github.com/hibou04-ops/omegaprompt/blob/main/docs/release/releases/v2.3.0.md)에서 자세한 조건을 확인할 수 있습니다.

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

선택 사항인 MCP 서버는 `mcp>=1.0.0,<2.0.0`을 지원합니다.

## 시작 · 단독 사용 · 도킹

**예제 파일이 포함된 소스 폴더에서 시작하세요.**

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

`omega-lock>=0.3.12,<0.4.0`은 자동으로 설치됩니다. 두 mini 패키지는 사전검사를 위한 선택 사항입니다.

[실제 연결 방식과 입력·출력](https://github.com/hibou04-ops/omega-lock/blob/main/DOCKING.md) · [전체 안내](https://github.com/hibou04-ops/omegaprompt/blob/main/README.ko.md)

MCP는 해당 배포명의 `[mcp]` extras와 기존 서버 명령을 사용합니다. 기존 FastMCP 계약은 SDK `>=1.0.0,<2.0.0` 범위로 유지합니다.


## 이야기 (60초)

점수가 가장 높은 프롬프트를 골랐다면 그 예제들은 이미 선택에 사용됐습니다. 처음 보는 입력에서는 전혀 다른 실수가 나올 수 있습니다. 보정 전에 평가용 문항을 따로 남겨 두고, 점수를 보기 전에 어떤 결과가 나오면 멈출지도 정하세요.

---

## omegaprompt가 실제로 하는 일

1. **데이터**에는 입력과 가능한 경우 참조 답안을 담습니다.
2. **평가 기준표**에는 점수를 매길 항목과 반드시 지켜야 할 규칙을 적습니다.
3. **후보 목록**에는 비교할 프롬프트를 넣습니다.

학습 파일과 평가 파일은 사용자가 따로 준비합니다. 학습 데이터로 설정을 고른 뒤, 평가용 문항에 같은 설정을 적용합니다. 같은 문항을 반복하면 일관성을 확인할 수 있습니다. 독립적인 평가를 하려면 후보를 고를 때 쓰지 않은 문항을 남겨 두세요.

---

## 설치

```bash
pip install omegaprompt
```

---

## 지금 바로 해보기 — API key도, 인터넷도 필요 없음

설치 후 소스 폴더에서 다음 명령을 실행하면 합성 데이터로 만든 보고서와 두 평가의 비교 결과를 확인할 수 있습니다.

```bash
python examples/demo_replay.py
omegaprompt report examples/reference/reference_artifact.json
python examples/evidence_comparison.py
```

보정 전 기준 점수, 학습 데이터에서 선택한 설정의 점수, 평가용 문항에서의 점수를 비교하세요. 예제는 격차 검사를 통과했습니다. `MISSING_PER_ITEM_SCORES`는 문항별 상관을 측정하지 못했다는 뜻입니다. 격차만으로 새 입력의 성능까지 알 수는 없습니다.

---

## 결과 읽기

- **`.status`**는 실행 상태입니다. `OK`여도 실제로 어떤 검사를 했고 무엇을 완화했는지 확인하세요.
- **`.ship_recommendation`**은 `ship`, `hold`, `experiment`, `block` 중 하나입니다. 최종 배포 결정은 별도입니다.

---

## 내 prompt에 직접 돌려보기

서로 겹치지 않는 학습·평가 파일과 평가 기준표, 후보 목록을 준비하세요. 아래 예제는 Anthropic과 OpenAI에 데이터를 보내며 요금이 발생할 수 있습니다. 두 제공자의 인증 정보를 미리 안전하게 설정하세요.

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

`omegaprompt report artifact.json`으로 결과를 읽습니다. 검사를 통과하지 못했을 때도 저장된 보고서에서 원인을 살펴볼 수 있습니다.

---

## 두 가지 실행 방식

- **`guarded`**가 기본값입니다. 제공자의 기능과 평가 조건을 엄격하게 검사합니다.
- **`expedition`**은 탐색을 위해 일부 조건을 완화하고 그 내역을 남깁니다. 점수와 함께 검토하세요.

---

## 당신이 이미 쓰는 eval 위에서 돌아갑니다

기존 입력은 데이터로, 채점 규칙은 평가 기준표로, 후보 설정은 변형 목록으로 옮깁니다. 다른 도구의 결과는 변환이 필요할 수 있습니다. 채점기를 선택할 때 [제공자별 기능표](docs/provider-capabilities.md)를 확인하세요.

---

## 쓸 만할 때 (그리고 아닐 때)

변경 이유와 검증 근거를 동료가 다시 확인해야 한다면 평가 기록을 남길 가치가 있습니다. 일회성 초안을 읽어 보는 작업에는 직접 검토만으로 충분할 수 있습니다.

---

공개 주장과 정확한 deterministic reference 지표는 생성된 [claim ledger](docs/claims/README_CLAIMS.generated.md)에서 추적합니다.

License: Apache 2.0. Copyright (c) 2026 hibou.
