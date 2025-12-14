# Deep Researcher 노드 구성

이 문서는 `deep_researcher` 그래프의 모든 노드 구성과 역할을 상세히 설명합니다.

## 그래프 구조 개요

```
Main Graph (deep_researcher)
├── clarify_with_user
├── write_research_brief
├── research_supervisor (Supervisor Subgraph)
│   ├── supervisor
│   └── supervisor_tools
└── final_report_generation

Supervisor Subgraph (research_supervisor)
├── supervisor
└── supervisor_tools
    └── [병렬 실행] researcher_subgraph

Researcher Subgraph (researcher_subgraph)
├── researcher
├── researcher_tools
└── compress_research
```

---

## Main Graph 노드

### 1. clarify_with_user

**위치**: `src/open_deep_research/deep_researcher.py:60-115`

**역할**: 사용자 입력을 분석하고 명확화 질문이 필요한지 판단합니다.

**입력 상태**:
- `AgentState.messages`: 사용자 메시지 목록

**출력**:
- `Command` 객체로 다음 노드로 라우팅:
  - `__end__`: 명확화 질문 반환 (사용자 응답 대기)
  - `write_research_brief`: 연구 진행

**사용 모델**:
- `research_model` (구조화된 출력: `ClarifyWithUser`)
- `max_tokens`: `research_model_max_tokens`
- 재시도: `max_structured_output_retries` (기본값: 3)

**프롬프트**: `clarify_with_user_instructions`

**설정 의존성**:
- `allow_clarification` (기본값: `True`): `False`이면 이 단계를 건너뛰고 바로 `write_research_brief`로 이동

**상태 업데이트**:
- `need_clarification=true`: `messages`에 명확화 질문 추가
- `need_clarification=false`: `messages`에 검증 메시지 추가

---

### 2. write_research_brief

**위치**: `src/open_deep_research/deep_researcher.py:118-175`

**역할**: 사용자 메시지를 구조화된 연구 브리프로 변환하고 Supervisor를 초기화합니다.

**입력 상태**:
- `AgentState.messages`: 사용자 메시지 및 이전 대화

**출력**:
- `Command` 객체: 항상 `research_supervisor`로 이동

**사용 모델**:
- `research_model` (구조화된 출력: `ResearchQuestion`)
- `max_tokens`: `research_model_max_tokens`
- 재시도: `max_structured_output_retries`

**프롬프트**: `transform_messages_into_research_topic_prompt`

**상태 업데이트**:
- `research_brief`: 생성된 연구 브리프 (문자열)
- `supervisor_messages`: Supervisor 초기화 메시지
  - `SystemMessage`: `lead_researcher_prompt` (시스템 프롬프트)
  - `HumanMessage`: 생성된 `research_brief`

---

### 3. research_supervisor (Supervisor Subgraph)

**위치**: `src/open_deep_research/deep_researcher.py:351-363`

**역할**: 연구 전략을 수립하고 연구자들에게 작업을 위임하는 서브그래프입니다.

**입력 상태**:
- `SupervisorState.supervisor_messages`: Supervisor 대화 기록
- `SupervisorState.research_brief`: 연구 브리프
- `SupervisorState.research_iterations`: 반복 횟수

**출력 상태**:
- `AgentState.notes`: 연구 결과 노트
- `AgentState.research_brief`: 연구 브리프

**서브그래프 노드**:
- `supervisor`: 연구 전략 수립 및 도구 선택
- `supervisor_tools`: 도구 실행 및 연구자 위임

**종료 조건**:
- `ResearchComplete` 도구 호출
- 최대 반복 횟수 초과 (`max_researcher_iterations`)
- 토큰 제한 초과
- 도구 호출 없음

---

### 4. final_report_generation

**위치**: `src/open_deep_research/deep_researcher.py:607-697`

**역할**: 모든 연구 결과를 통합하여 최종 보고서를 생성합니다.

**입력 상태**:
- `AgentState.notes`: 모든 연구 결과 노트
- `AgentState.research_brief`: 연구 브리프
- `AgentState.messages`: 사용자 메시지 및 이전 대화

**출력**:
- `final_report`: 생성된 최종 보고서 (문자열)
- `messages`: 최종 보고서를 포함한 메시지 목록
- `notes`: 빈 배열로 초기화 (override)

**사용 모델**:
- `final_report_model`
- `max_tokens`: `final_report_model_max_tokens`

**프롬프트**: `final_report_generation_prompt`

**재시도 로직**:
- 최대 3회 재시도
- 토큰 제한 초과 시:
  - 첫 번째 재시도: 모델 토큰 제한의 4배를 문자 수로 추정하여 트렁케이션
  - 이후 재시도: 이전 제한의 90%로 점진적 감소

**에러 처리**:
- 토큰 제한 초과: 점진적 트렁케이션 후 재시도
- 기타 에러: 즉시 에러 메시지 반환
- 모든 재시도 실패: 에러 메시지 반환

---

## Supervisor Subgraph 노드

### 1. supervisor

**위치**: `src/open_deep_research/deep_researcher.py:178-223`

**역할**: 연구 전략을 분석하고 도구를 선택하여 연구 작업을 위임합니다.

**입력 상태**:
- `SupervisorState.supervisor_messages`: Supervisor 대화 기록

**출력**:
- `Command` 객체: 항상 `supervisor_tools`로 이동

**사용 모델**:
- `research_model` (도구 바인딩)
- `max_tokens`: `research_model_max_tokens`
- 재시도: `max_structured_output_retries`

**사용 가능한 도구**:
1. **ConductResearch**: 연구 작업을 연구자에게 위임
   - `research_topic` (str): 연구할 주제 (상세한 설명 필요)
2. **ResearchComplete**: 연구 완료 신호
3. **think_tool**: 전략적 사고 및 반성

**프롬프트**: `lead_researcher_prompt` (시스템 프롬프트로 초기화 시 설정)

**상태 업데이트**:
- `supervisor_messages`: LLM 응답 추가
- `research_iterations`: 1 증가

---

### 2. supervisor_tools

**위치**: `src/open_deep_research/deep_researcher.py:225-349`

**역할**: Supervisor가 호출한 도구를 실행하고 연구자들에게 작업을 위임합니다.

**입력 상태**:
- `SupervisorState.supervisor_messages`: 최근 메시지에 도구 호출 포함
- `SupervisorState.research_iterations`: 현재 반복 횟수

**출력**:
- `Command` 객체:
  - `supervisor`: 연구 계속
  - `__end__`: 연구 완료

**처리하는 도구**:

#### think_tool
- 전략적 사고를 기록하는 ToolMessage 생성
- Supervisor 대화에 추가하여 계속 진행

#### ConductResearch
- 최대 `max_concurrent_research_units` 개의 연구 작업만 병렬 실행
- 초과된 작업은 에러 메시지 반환
- `asyncio.gather`로 병렬 실행:
  ```python
  researcher_subgraph.ainvoke({
      "researcher_messages": [HumanMessage(content=research_topic)],
      "research_topic": research_topic
  }, config)
  ```
- 각 연구 결과를 `compressed_research`로 받아 ToolMessage 생성
- 모든 연구 결과의 `raw_notes`를 집계하여 `raw_notes` 상태 업데이트

#### ResearchComplete
- 즉시 종료 조건으로 처리

**종료 조건**:
1. `research_iterations > max_researcher_iterations`
2. 도구 호출 없음 (`no_tool_calls`)
3. `ResearchComplete` 도구 호출
4. 토큰 제한 초과 또는 기타 예외 발생

**상태 업데이트**:
- 종료 시: `notes` (도구 호출에서 추출), `research_brief` 반환
- 계속 시: `supervisor_messages`에 ToolMessage 추가, `raw_notes` 업데이트

---

## Researcher Subgraph 노드

### 1. researcher

**위치**: `src/open_deep_research/deep_researcher.py:365-424`

**역할**: 특정 주제에 대한 집중 연구를 수행합니다.

**입력 상태**:
- `ResearcherState.researcher_messages`: 연구자 대화 기록
- `ResearcherState.research_topic`: 연구 주제
- `ResearcherState.tool_call_iterations`: 도구 호출 반복 횟수

**출력**:
- `Command` 객체: 항상 `researcher_tools`로 이동

**사용 모델**:
- `research_model` (도구 바인딩)
- `max_tokens`: `research_model_max_tokens`
- 재시도: `max_structured_output_retries`

**사용 가능한 도구**:
- 검색 도구: `get_all_tools(config)`에서 가져옴
  - `tavily_search`: Tavily 검색 API
  - `web_search`: OpenAI/Anthropic 네이티브 웹 검색
  - MCP 도구: 설정된 MCP 서버의 도구들
- `think_tool`: 전략적 사고
- `ResearchComplete`: 연구 완료 신호

**프롬프트**: `research_system_prompt`
- MCP 프롬프트 포함 (`mcp_prompt`)

**에러 처리**:
- 도구가 없으면 `ValueError` 발생:
  > "No tools found to conduct research: Please configure either your search API or add MCP tools to your configuration."

**상태 업데이트**:
- `researcher_messages`: LLM 응답 추가
- `tool_call_iterations`: 1 증가

---

### 2. researcher_tools

**위치**: `src/open_deep_research/deep_researcher.py:435-509`

**역할**: 연구자가 호출한 도구를 실행합니다.

**입력 상태**:
- `ResearcherState.researcher_messages`: 최근 메시지에 도구 호출 포함
- `ResearcherState.tool_call_iterations`: 현재 반복 횟수

**출력**:
- `Command` 객체:
  - `researcher`: 연구 계속
  - `compress_research`: 연구 완료

**조기 종료 조건**:
- 도구 호출 없음 (네이티브 웹 검색 포함)
- 네이티브 웹 검색 감지: `openai_websearch_called()` 또는 `anthropic_websearch_called()`

**도구 실행**:
- 모든 도구 호출을 `asyncio.gather`로 병렬 실행
- `execute_tool_safely` 헬퍼 함수로 안전하게 실행 (에러 시 에러 메시지 반환)
- 각 도구 결과를 ToolMessage로 변환

**종료 조건** (도구 실행 후):
1. `tool_call_iterations >= max_react_tool_calls`
2. `ResearchComplete` 도구 호출

**상태 업데이트**:
- 종료 시: `researcher_messages`에 ToolMessage 추가 후 `compress_research`로 이동
- 계속 시: `researcher_messages`에 ToolMessage 추가 후 `researcher`로 복귀

---

### 3. compress_research

**위치**: `src/open_deep_research/deep_researcher.py:511-585`

**역할**: 연구 결과를 압축하고 요약합니다.

**입력 상태**:
- `ResearcherState.researcher_messages`: 모든 연구 대화 및 도구 결과

**출력**:
- `compressed_research`: 압축된 연구 요약 (문자열)
- `raw_notes`: 원시 노트 (도구 및 AI 메시지 내용)

**사용 모델**:
- `compression_model`
- `max_tokens`: `compression_model_max_tokens`

**프롬프트**:
- 시스템: `compress_research_system_prompt`
- 사용자: `compress_research_simple_human_message` (연구 모드에서 압축 모드로 전환 지시)

**재시도 로직**:
- 최대 3회 시도
- 토큰 제한 초과 시: `remove_up_to_last_ai_message`로 메시지 제거 후 재시도
- 모든 시도 실패 시: 에러 메시지 반환

**노트 추출**:
- `filter_messages(researcher_messages, include_types=["tool", "ai"])`로 도구 및 AI 메시지만 추출
- 모든 메시지 내용을 `\n`으로 연결하여 `raw_notes` 생성

---

## 그래프 엣지 구성

### Main Graph 엣지

```python
START → clarify_with_user
clarify_with_user → write_research_brief (조건부: need_clarification=false)
clarify_with_user → END (조건부: need_clarification=true)
write_research_brief → research_supervisor
research_supervisor → final_report_generation
final_report_generation → END
```

### Supervisor Subgraph 엣지

```python
START → supervisor
supervisor → supervisor_tools
supervisor_tools → supervisor (조건부: 계속 연구 필요)
supervisor_tools → END (조건부: 종료 조건 충족)
```

### Researcher Subgraph 엣지

```python
START → researcher
researcher → researcher_tools
researcher_tools → researcher (조건부: 계속 연구 필요)
researcher_tools → compress_research (조건부: 종료 조건 충족)
compress_research → END
```

---

## 상태 관리

### AgentState (Main Graph)
- `messages`: 사용자 및 AI 메시지
- `supervisor_messages`: Supervisor 대화 (override_reducer)
- `research_brief`: 연구 브리프
- `raw_notes`: 원시 연구 노트 (override_reducer)
- `notes`: 처리된 연구 노트 (override_reducer)
- `final_report`: 최종 보고서

### SupervisorState (Supervisor Subgraph)
- `supervisor_messages`: Supervisor 대화 (override_reducer)
- `research_brief`: 연구 브리프
- `research_iterations`: 반복 횟수
- `notes`: 연구 노트 (override_reducer)
- `raw_notes`: 원시 노트 (override_reducer)

### ResearcherState (Researcher Subgraph)
- `researcher_messages`: 연구자 대화 (operator.add)
- `tool_call_iterations`: 도구 호출 반복 횟수
- `research_topic`: 연구 주제
- `compressed_research`: 압축된 연구 결과
- `raw_notes`: 원시 노트 (override_reducer)

### ResearcherOutputState (Researcher Subgraph 출력)
- `compressed_research`: 압축된 연구 결과
- `raw_notes`: 원시 노트 (override_reducer)

---

## 병렬 처리

### Supervisor의 ConductResearch
- 최대 `max_concurrent_research_units` 개의 `researcher_subgraph` 인스턴스를 `asyncio.gather`로 병렬 실행
- 초과된 작업은 에러 메시지 반환

### Researcher의 도구 호출
- 여러 도구 호출을 `asyncio.gather`로 병렬 실행
- 각 도구는 `execute_tool_safely`로 안전하게 실행

---

## 설정 파라미터 요약

### 일반 설정
- `allow_clarification`: 명확화 단계 활성화 여부 (기본값: `True`)
- `max_structured_output_retries`: 구조화된 출력 재시도 횟수 (기본값: 3)

### 연구 설정
- `max_concurrent_research_units`: 병렬 연구 단위 수 (기본값: 5)
- `max_researcher_iterations`: Supervisor 최대 반복 횟수 (기본값: 6)
- `max_react_tool_calls`: Researcher 최대 도구 호출 횟수 (기본값: 10)
- `search_api`: 검색 API 선택 (기본값: `TAVILY`)

### 모델 설정
- `research_model`: 연구 모델 (기본값: `"openai:gpt-4.1"`)
- `research_model_max_tokens`: 연구 모델 최대 토큰 (기본값: 10000)
- `compression_model`: 압축 모델 (기본값: `"openai:gpt-4.1"`)
- `compression_model_max_tokens`: 압축 모델 최대 토큰 (기본값: 8192)
- `final_report_model`: 최종 보고서 모델 (기본값: `"openai:gpt-4.1"`)
- `final_report_model_max_tokens`: 최종 보고서 모델 최대 토큰 (기본값: 10000)
- `summarization_model`: 요약 모델 (기본값: `"openai:gpt-4.1-mini"`)
- `summarization_model_max_tokens`: 요약 모델 최대 토큰 (기본값: 8192)
- `max_content_length`: 웹페이지 최대 문자 길이 (기본값: 50000)

### MCP 설정
- `mcp_config`: MCP 서버 설정
- `mcp_prompt`: MCP 도구에 대한 추가 지시사항
