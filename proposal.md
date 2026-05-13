# PRD — Liquid Agent Organization (working title: `liquid-org`)

**작성자**: 이융복
**작성일**: 2026-05-06
**상태**: v0 draft — 팀 리뷰용. 컨셉은 굳히되 구체 프레임워크/스택 선택은 의도적으로 미정.

---

## 0. 목표 (한 줄)

> **에이전트 조직(team graph)을 코드가 아니라 "데이터"로 다룬다 — 과거에 잘 작동했던 조직 구조를 캐시하고, 새 task가 들어오면 그 풀에서 적절한 구조를 가져오거나 새로 조립한다. 그리고 결과를 다시 풀에 되돌려 조직이 시간에 따라 *유기적으로* 진화한다.**

4주 후 v0.1 합격선:
- **하나의 도메인 (코드 refactor)** 에서, 사람이 팀 구조를 매번 수동으로 짜지 않고 시스템이 (a) 과거 구조를 재사용하거나 (b) 풀에서 새 구조를 조립해서 실행한다. (Quant 리서치 / 글쓰기는 v0.2 stretch.)
- 같은 task를 N=5+ trial로 두 가지 모드(retrieval ON / OFF)로 돌렸을 때, **retrieval ON 모드가 사전 등록된 메트릭에서 random-baseline 대비 통계적으로 유의한 개선** 을 보임.

---

## 1. 무엇을 만들 것인가

**메타 레이어 — "조직 자체가 첫 시민(first-class citizen)인 에이전트 운영 환경."**

기존 멀티에이전트 프레임워크의 한계는 "팀이 코드로 박혀있다"는 것. CrewAI든 AutoGen이든 LangGraph든, 팀의 역할/구조/연결은 프로젝트 시작 시점에 하드코딩되고, task가 끝나면 그대로 사라진다. 다음 task엔 새 팀을 또 짠다.

`liquid-org`는 그 위에 한 층을 더 얹는다 — **조직 구조 자체가 캐시 가능, 검색 가능, 재구성 가능, 진화 가능한 객체**가 되는 환경.

핵심 4 컴포넌트 (구체 구현은 v0.1에서 결정):

1. **Talent Pool** — 조직 전체가 공유하는 에이전트 풀. 각 에이전트는 페르소나/툴/메모리/과거 성과를 들고 다님. task가 끝나도 죽지 않음. 다음 task에서 다시 호출됨.
2. **Org Graph Store** — "과거에 task X에 대해 이런 팀 구조(누가-누구와-어떻게)가 있었고, 결과는 이랬다"를 저장하는 store. 구조는 노드(talent pool 참조) + 엣지(통신 패턴) + task 메타데이터 + 결과 메트릭.
3. **Composition Layer** — 새 task가 들어오면: (a) 비슷한 task의 과거 org graph가 있으면 retrieve해서 시작점으로, (b) 없으면 talent pool에서 적합한 멤버를 고르고 새 구조를 조립, (c) 둘 다 애매하면 사람이 개입해서 시드 구조 제공.
4. **Feedback Loop** — task 끝나면 (org structure, outcome metrics)을 store에 되돌려 씀. 잘 작동한 구조/에이전트는 위로, 안 되는 건 아래로. 조직이 시간에 따라 *진화*.

> 한 줄 요약: "Team-as-data. 조직이 끝날 때 사라지지 않고, 다음 task에 재료로 돌아온다."

---

## 2. 왜 (문제 정의 / 가설)

### 문제
멀티에이전트 프레임워크는 많지만 — **task 간에 학습이 누적되지 않는다**. 매 프로젝트마다 팀 구조를 다시 짜고, 잘 작동했던 페르소나/툴/통신 패턴은 코드 밖으로 새어나가서 소실된다. 결과적으로:
- 새 task 시작 비용이 매번 일정함 (학습 곡선이 평평).
- 팀에 어떤 "역할 / 능력"이 누적돼 있는지 한눈에 안 보임 (조직도 자체가 휘발성).
- 잘 작동한 구조를 다른 task에 가져다 쓰려면 사람이 머릿속에서 패턴 매칭.

### 가설
1. **조직 구조를 데이터로 다루면 task 간 학습이 누적**된다 — 두 번째 비슷한 task부터 시작 비용이 급감.
2. **에이전트가 task를 넘어 살아남으면 talent pool이 시간에 따라 두꺼워짐** — 매번 처음부터 만드는 대신 적절한 멤버를 *고르는* 문제로 전환.
3. **유기적 진화 (잘 되는 구조/에이전트는 자주 호출, 안 되는 건 archive)** 가 manual curation보다 빠르게 좋은 조직으로 수렴한다.
4. 이 메타 레이어는 **특정 프레임워크에 종속될 이유가 없다** — talent / org graph / composition은 *추상적 contract*로 정의되고, 그 아래에 LangGraph든 CrewAI든 AutoGen이든 Claude Code 서브에이전트든 plug-in 가능해야 함. 구체 선택은 task 별로 달라질 수 있음.

### 왜 *지금*
- 멀티에이전트 프레임워크가 빠르게 표준화되고 있음 (A2A 프로토콜, MCP, OpenAI Agents Service, LangGraph Platform). 조직 layer가 표준화 *직전*이지만 아무도 안 만들었음 — 시장 빈자리.
- 모델 가격이 떨어지면서 에이전트 호출 비용이 더 이상 병목이 아님 → 진짜 병목은 *어떤 에이전트들을 어떻게 엮을지 정하는 사람의 시간*. 그걸 데이터로 자동화하는 게 다음 자릿수 가속.

---

## 3. 4주 로드맵

> 컨셉을 못 박고 minimum-viable feedback loop를 1바퀴 돌리는 게 v0.1의 목표. 구체 프레임워크/스택 선택은 W1에 결정하되 *어느 것을 선택해도 컨셉이 살아남도록* 추상화 우선.

### Week 1 — Contract + 런타임 + Eval Harness 동시 결정
- **런타임 결정 (오늘 못 박음)**: **LangGraph + LangGraph Platform Assistants**. 이유: (a) Assistant 영속화가 talent registry primitive와 가장 가까움, (b) checkpointer가 org graph instance state 저장에 그대로 사용 가능, (c) Python 단일 의존성. v0.2에 다른 런타임 어댑터 평가는 별개. (Claude Code 서브에이전트는 cockpit 사용용, 런타임 substrate 아님.)
- **Talent schema**: `{id, persona, tools, langgraph_assistant_id, model_preference, performance_history, tags, schema_version}`. **Memory model commit**: talent 메모리는 LangGraph thread state에 저장 (런타임-owned opaque blob). task 간 transfer는 *identity + performance_history만*; live memory는 의도적으로 transfer 안 함. "talent이 살아남는다" = config + 통계가 살아남는다, 대화 메모리는 task-bounded.
- **Org graph schema**: `{id, task_signature_v2, nodes: [talent_id], edges: [...], runtime_config, outcome_metrics_normalized, raw_outcome, parent_graph_id?, schema_version}`.
  - `task_signature_v2` = `{embedding, tool_requirements, decision_depth, output_modality}` — raw 임베딩 단독 사용 금지. 코사인은 4가지 axis 중 하나만.
- **Composition contract**: 함수 시그니처 + **invariants 명시**: idempotency (동일 입력 → 동일 출력), determinism conditions, retrieval threshold, fallback tree.
- **Feedback contract**: outcome 정규화 함수 정의 — z-score per-task-class. cross-task 비교는 z-스코어드 메트릭만 사용.
- **Eval harness 결정 (W3 cost bomb 제거)**: 1개 도메인(코드 refactor) 선택 → grader = 자동 (lint pass rate + test pass rate + LOC delta + 회귀 테스트 통과). LLM-judge는 보조만, primary 메트릭 아님.
- **Concurrency**: v0.1은 **순차 task만** (병렬 task 미지원으로 명시 — talent state race 회피). 병렬은 v0.2 Postgres + row-level lock으로.
- **Schema migration**: 모든 schema에 `schema_version` 필드 + alembic-style migration. SQLite는 dev only, prod는 W4 또는 v0.2에 Postgres.
- W1 산출물 = 4개 schema/contract 문서 + invariants + memory model commit 문서 + eval harness 명세.

### Week 2 — Talent Pool + Org Store + 런타임 PoC
- LangGraph Assistant 위에 talent registry 매핑 — 각 talent = 하나의 versioned Assistant.
- SQLite 백엔드 (dev), schema versioning 활성화.
- 시드 talent 5–7개: refactor 도메인 특화 (`code-reader, refactor-proposer, test-runner, lint-auditor, diff-summarizer, regression-checker, planner`).
- 시드 org graph 2–3개: `linear (read→propose→test→audit)`, `hub-and-spoke (planner-주도)`, `debate (proposer ↔ auditor)`.
- 런타임 PoC: 시드 graph 1개를 LangGraph 위에 실제로 컴파일 + 실행 + 체크포인트 회수까지 end-to-end.
- **W2 mid kill-switch (Day 8)**: 시드 graph 1개가 LangGraph에서 안 돌아가면 → contract 단순화 + dogfood 단일 task로 추가 축소.

### Week 3 — Composition + Feedback + 자동 채점
- Composition v0: task → task_signature_v2 (multi-axis 매칭) → org store retrieve. 매칭 점수 < threshold면 LLM이 talent_pool에서 선발 + 시드 토폴로지 중 1개 선택 (생성형 토폴로지 합성은 v0.2).
- Feedback v0: 자동 grader가 outcome 회수 → z-score per task class (이번 도메인은 task class 1개로 시작) → talent `performance_history` append, org `outcome_metrics` 업데이트.
- Archive 정책: N=10회 미사용 *그리고* z-score 평균 하위 50%면 talent에 `archived: true` 마킹 (실제 삭제 X). 4주 안에 archive 발동 어렵겠지만 정책은 박아둠.
- **사전 등록 (pre-registration)**: §4 메트릭/threshold/시도 횟수/통계 테스트를 W3 시작 시점에 별도 파일로 동결. dogfood 결과 보고 메트릭 조정 금지.

### Week 4 — Single-Domain Dogfood + 버퍼
- 도메인 1개 (코드 refactor) × 시드 task 5+개 × 두 모드(retrieval ON / OFF) × N=5 trials → 사전 등록된 메트릭으로 비교.
- 진화 검증: talent / org store에 누적된 호출 분포, performance_history, retrieval hit/miss 비율 dump.
- W4 후반 = 명시적 슬립 버퍼.
- **stretch (시간 남으면)**: 두 번째 도메인(글쓰기 또는 quant) 1개 task만 추가 — 진짜 cross-domain transfer 가능성 sneak peek.

---

## 4. 성공 기준 / 검증 방법

**모든 메트릭은 W3 시작 시점에 사전 등록(pre-registered) — 결과 보고 조정 금지.**

**Hard metrics (사전 등록 + baseline 비교)**
1. **Retrieval lift (primary)**: 동일 task 세트에 대해 retrieval ON vs OFF 두 모드, 각 N=5 trial. ON 모드의 (lint+test pass rate + LOC delta 정규화) 평균이 OFF 모드 대비 paired t-test p<0.10에서 유의하게 높음. **Null hypothesis = retrieval은 random selection 대비 의미 없음.**
2. **Composition completeness**: dogfood task 5+ 중 인간 개입(수동 graph 편집) 없이 *완주한* 비율 ≥ 80%. (W3 freeze 이후 graph 수동 편집 0건이 baseline.)
3. **Pool usage 분포 (참고용, 합격 기준 아님)**: 호출 분포 Gini를 random-pick 시뮬레이션 baseline과 비교. baseline 대비 +Δ가 있으면 진화 흔적 후보 (단독 합격 metric으로 못 박지 않음 — sampling artifact 위험).
4. **Replay 가능성**: 임의 과거 task 1개를 동일 talent_id + org_graph_id로 재실행 시 outcome z-score |Δ| < 1.0 이내.

**Soft metrics**
- 본인이 다음 refactor task를 시작할 때 무의식적으로 이 시스템에 던지게 되는가.
- W4 후 talent pool에 시드 7개 → 9개 이상으로 자연 추가됨 (= 풀이 mental model에 들어옴).

---

## 5. 필요한 리소스 · 의존성 · 리스크

### 리소스
- LLM 비용: dogfood 3개 task × 반복 실행 × 진화 루프. 예상 $200–500 / 4주 (Hermes/오픈 모델 + 일부 frontier).
- 본인 시간: 풀타임 4주.
- 인프라: 로컬 SQLite + 옵션 벡터 DB (Chroma 등). 클라우드 비용 미미.

### 의존성
- **LangGraph + LangGraph Platform Assistants** — W1에 결정. v0.2에 다른 런타임 어댑터 평가.
- 임베딩 모델 1개 (OpenAI / Voyage / sentence-transformers) — task signature multi-axis 중 1개.
- 자동 grader 도구 — `ruff` (lint), `pytest` (test), `git diff` (LOC delta). LLM-judge는 보조만.
- 옵션: A2A 프로토콜 / MCP — v0.2 multi-runtime 시점.

### 리스크 (정직하게)
1. **추상화 함정**: 4개 contract를 너무 추상적으로 정의하면 4주 안에 어느 것도 구체화 못 함. → W1에 LangGraph 런타임 못 박음 + invariants 명시 + memory model commit.
2. **Composition 무지성**: raw 임베딩 코사인 단독 사용 금지 (§3 W1 task_signature_v2). multi-axis 매칭으로 시작.
3. **메모리 persistence 모호성**: hypothesis 2가 load-bearing이었음. v0.1은 *"identity + performance_history만 transfer, live memory는 task-bounded"* 로 의도적 축소. 이걸 인정 안 했으면 vibe였음.
4. **Eval cost bomb**: 자동 grader (ruff + pytest + git diff)로 도메인 1개에 한해 해소. 다른 도메인 추가 시 같은 작업 반복 — v0.2 cost 인식.
5. **선행 연구 중복**: §6 참조. Voyager (skill library 진화), ChatDev, CAMEL Workforce 등이 부분 커버. 우리 wedge는 *4 컴포넌트 통합 + framework-agnostic*.
6. **"vibe project"로 끝남**: §3 W2 mid kill-switch (Day 8) + 사전 등록 메트릭으로 방어.
7. **메트릭 사후 조정 (p-hacking)**: §3 W3 시작 시점에 사전 등록 강제 — 결과 보고 조정 금지를 PRD에 명시.
8. **4주 스코프**: 의도적으로 1-domain으로 축소 (3 → 1). W4 후반 = 명시적 슬립 버퍼.
9. **Composition v0이 retrieval-or-LLM-pick switch에 그침**: 진짜 graph rewriting / 토폴로지 합성은 v0.2. v0.1은 *"시드 토폴로지 중 선택 + retrieval 매칭"* 까지만이라고 명시.

---

## 6. 선행 연구 & Wedge

조직 레이어 컨셉은 비어있지 않지만, 5개 컴포넌트(talent pool + org store + composition + feedback + 유기 진화)를 통합한 product는 **현재 부재**.

### 부분 커버 스택
- **Voyager (Wang et al., NVIDIA 2023)** — Minecraft 환경에서 *skill library가 시간에 따라 자동 성장*. **우리 talent pool 진화 컨셉의 가장 가까운 학술 prior.** 미흡: 단일 에이전트, 멀티에이전트 조직 없음. 우리는 multi-agent로 확장.
- **ChatDev** — 소프트웨어 회사 시뮬레이션, 역할 파이프라인 영속화. ~50%. 미흡: 역할이 고정, 진화 없음.
- **CAMEL-AI / Workforce** — 동적 role-playing societies. ~50%. 미흡: task 간 누적/캐시.
- **LangGraph Platform Assistants** — agent config 영속화 + 호출. ~45%. *우리가 substrate로 채택*. 미흡: 팀 구조 검색/조립 메타 레이어 없음.
- **MetaGPT (v1/v2)** — agent-as-company. ~40%. 미흡: 역할이 코드 박힘.
- **Letta** — single-agent persistent memory의 끝판왕. ~35%. 미흡: 멀티에이전트 조직.
- **OpenAI Swarm / AutoGen GroupChat manager / Crew Manager** — 동적 role 할당 / 핸드오프. ~30%. 미흡: 영속화/진화/talent pool.
- **Stanford STORM / Agent Hospital / AgentSociety (Park 2024)** — 도메인-specific 멀티에이전트 dogfood. 도메인 lock-in.
- **A2A 프로토콜 (Google, 2025-04)** — agent-to-agent 통신 표준. wire spec만 제공, org layer 부재.
- **Society of Mind / 하이라키컬 MAS 문헌** — 수십 년 연구 — org 구조의 데이터화는 학술적으로 오래된 아이디어. 우리는 LLM 시대 재구현.

### 2025–2026 신규 경쟁자 (W1 리서치 시점 추가)
- **AWS Agent Registry (Apr 2026, public preview)** — 엔터프라이즈 거버넌스 중심의 에이전트 인벤토리 / 디스커버리. ~40%. 미흡: 거버넌스 ≠ task-boundary persistence, 진화 루프 없음. **wedge pillar 1 부분 잠식.**
- **Microsoft Agent 365 (Nov 2025, Ignite 발표)** — 엔터프라이즈 에이전트 control plane / 모니터링. ~35%. 미흡: governance 위주, talent pool / outcome feedback 미발표. **wedge pillar 1 부분 잠식.**
- **Agent Spec (arXiv 2504.00587, 2025)** — framework-agnostic agent 정의 DSL. LangGraph/AutoGen/WayFlow 간 portable. ~35%. 미흡: 개별 에이전트 정의의 portability에 한정, 팀 구조 / 진화 루프 부재. **wedge pillar 3 부분 잠식.**
- **MetaGPT MGX + SPO/AOT (Feb 2025)** — adaptive role learning / SOP evolution 논문 출시. 역할 진화는 다루지만 코드-박힘 한계는 그대로. ~45%.
- **Cognition Devin 2.0 / MultiDevin (Apr 2025)** — 병렬 Devin 실행. 팀 레벨 병렬화이지 org-as-data 아님. ~25%.

### 우리 wedge (미점유 공간, 2026-05 시점 재확인)
1. **조직 구조 자체가 first-class 데이터** (저장/검색/재사용/진화 가능). *— AWS Registry / MS Agent 365가 governance 측면 부분 점유.*
2. **Talent pool이 task 경계를 넘어 살아남음** — 매 프로젝트가 처음부터가 아니라 *고르는 문제*로. *— 단일 에이전트 (Letta) 외 멀티에이전트 영역 미점유.*
3. **Framework-agnostic 추상화** — LangGraph든 CAMEL이든 Claude Code 서브에이전트든 어댑터로 plug-in. lock-in 거부. *— Agent Spec이 개별 에이전트 레벨에서 부분 점유.*
4. **Outcome → Org 진화 피드백 루프** — 사람이 매번 큐레이션하지 않아도 시간에 따라 좋은 구조로 수렴.

**핵심 wedge 재정의:** 위 4개를 *통합한* 시스템은 여전히 부재. 특히 **persistent Talent Pool × outcome→evolution feedback** 콤보는 어디서도 안 나옴. v0.1 베팅 포인트.

### 4주 전략
컨셉/contract를 W1에 굳히고, W2에 1개 런타임으로 PoC, W3에 composition + feedback, W4에 3개 task dogfood. **구체 프레임워크 선택은 의도적으로 W2까지 유보** — contract가 잘 정의되면 어느 런타임이든 작동해야 한다는 검증.

---

## 7. 열린 질문 (팀 리뷰에서 결정)

- **사전 등록 메트릭 threshold**: §4 retrieval lift p<0.10이 적절한가? N=5 trial이 통계 power에 충분한가, 늘려야 하나?
- **시드 talent 7개 명단 확정**: refactor 도메인 특화 명단(`code-reader, refactor-proposer, test-runner, lint-auditor, diff-summarizer, regression-checker, planner`)이 적절한가? 추가/제외 의견?
- **Stretch 도메인 선택**: W4에 시간 남으면 두 번째 도메인은 글쓰기 vs quant 1개? — 글쓰기는 자동 채점 어렵고, quant은 자동 채점 가능하지만 도구 셋업 비용 큼.
- **Memory model 재논의 시점**: v0.1은 "identity만 transfer" 의도적 축소. v0.2에서 live memory transfer 시도할지, 그렇다면 어느 런타임의 memory primitive가 가장 portable한지.
- *(결정됨)*: 런타임 = LangGraph + LangGraph Platform Assistants. v0.2까지 변경 없음.
- *(결정됨)*: dogfood = 코드 refactor 1 도메인. quant/글쓰기는 v0.2.
- *(결정됨)*: scope = 개인 dogfood + framework primitive. 팀 채택은 비목표. 이전 quant-team PRD는 v0.2에 *첫 dogfood instance*로 흡수 가능성 보류.
