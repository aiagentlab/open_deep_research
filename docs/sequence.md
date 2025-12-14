# Deep Researcher 시퀀스 다이어그램

이 문서는 Open Deep Research의 `deep_researcher` 그래프 실행 흐름을 시퀀스 다이어그램으로 설명합니다.

## 전체 흐름

```mermaid
sequenceDiagram
    participant User
    participant MainGraph as Main Graph<br/>(deep_researcher)
    participant Clarify as clarify_with_user
    participant Brief as write_research_brief
    participant Supervisor as research_supervisor<br/>(Supervisor Subgraph)
    participant SupervisorNode as supervisor
    participant SupervisorTools as supervisor_tools
    participant Researcher as researcher_subgraph<br/>(Researcher Subgraph)
    participant ResearcherNode as researcher
    participant ResearcherTools as researcher_tools
    participant Compress as compress_research
    participant FinalReport as final_report_generation

    User->>MainGraph: 입력 메시지
    MainGraph->>Clarify: clarify_with_user 실행
    
    alt clarification 필요
        Clarify->>User: 명확화 질문 반환
        Clarify->>MainGraph: END (사용자 응답 대기)
        User->>MainGraph: 응답 메시지
        MainGraph->>Clarify: clarify_with_user 재실행
    end
    
    Clarify->>Brief: write_research_brief 실행
    Brief->>Brief: ResearchQuestion 생성<br/>(research_brief)
    Brief->>Supervisor: research_supervisor 시작
    
    Supervisor->>SupervisorNode: supervisor 실행
    SupervisorNode->>SupervisorNode: ConductResearch, ResearchComplete,<br/>think_tool 중 선택
    SupervisorNode->>SupervisorTools: supervisor_tools 실행
    
    alt ConductResearch 호출
        SupervisorTools->>Researcher: 병렬로 researcher_subgraph 실행<br/>(최대 max_concurrent_research_units)
        
        loop 각 연구자별 반복
            Researcher->>ResearcherNode: researcher 실행
            ResearcherNode->>ResearcherNode: 검색 도구, think_tool,<br/>ResearchComplete 중 선택
            ResearcherNode->>ResearcherTools: researcher_tools 실행
            ResearcherTools->>ResearcherTools: 도구 실행 (검색, MCP 등)
            
            alt 계속 연구 필요
                ResearcherTools->>ResearcherNode: researcher로 복귀
            else 연구 완료 또는 최대 반복 도달
                ResearcherTools->>Compress: compress_research 실행
                Compress->>Compress: 연구 결과 압축 및 요약
                Compress->>Researcher: compressed_research 반환
            end
        end
        
        Researcher->>SupervisorTools: 연구 결과 반환
        SupervisorTools->>SupervisorNode: ToolMessage로 결과 전달
    else think_tool 호출
        SupervisorTools->>SupervisorTools: 전략적 사고 기록
        SupervisorTools->>SupervisorNode: supervisor로 복귀
    else ResearchComplete 호출
        SupervisorTools->>Supervisor: END (연구 완료)
    end
    
    alt 최대 반복 초과 또는 ResearchComplete
        Supervisor->>FinalReport: final_report_generation 실행
    else 계속 연구 필요
        SupervisorNode->>SupervisorTools: supervisor_tools로 복귀
    end
    
    FinalReport->>FinalReport: 모든 연구 결과 통합
    FinalReport->>FinalReport: 최종 보고서 생성
    FinalReport->>MainGraph: final_report 반환
    MainGraph->>User: 최종 보고서 반환
```

## 주요 서브그래프 상세

### Supervisor Subgraph

```mermaid
sequenceDiagram
    participant Supervisor as Supervisor Subgraph
    participant SupervisorNode as supervisor
    participant SupervisorTools as supervisor_tools
    participant Researcher as researcher_subgraph

    Supervisor->>SupervisorNode: START
    SupervisorNode->>SupervisorNode: LLM 호출<br/>(ConductResearch, ResearchComplete, think_tool)
    SupervisorNode->>SupervisorTools: supervisor_tools 실행
    
    alt ConductResearch 호출
        SupervisorTools->>Researcher: 병렬 실행 (asyncio.gather)
        Researcher-->>SupervisorTools: compressed_research 반환
        SupervisorTools->>SupervisorTools: ToolMessage 생성
    else think_tool 호출
        SupervisorTools->>SupervisorTools: 전략적 사고 기록
    else ResearchComplete 호출
        SupervisorTools->>Supervisor: END
    end
    
    alt 계속 연구 필요
        SupervisorTools->>SupervisorNode: supervisor로 복귀
    else 종료 조건 충족
        SupervisorTools->>Supervisor: END (notes, research_brief 반환)
    end
```

### Researcher Subgraph

```mermaid
sequenceDiagram
    participant Supervisor as Supervisor
    participant Researcher as Researcher Subgraph
    participant ResearcherNode as researcher
    participant ResearcherTools as researcher_tools
    participant Compress as compress_research
    participant Tools as 검색 도구<br/>(Tavily, Web Search, MCP)

    Supervisor->>Researcher: research_topic 전달
    Researcher->>ResearcherNode: START
    
    loop 최대 max_react_tool_calls까지
        ResearcherNode->>ResearcherNode: LLM 호출<br/>(도구 선택)
        ResearcherNode->>ResearcherTools: researcher_tools 실행
        
        alt 검색 도구 호출
            ResearcherTools->>Tools: 검색 실행
            Tools-->>ResearcherTools: 검색 결과 반환
            ResearcherTools->>ResearcherTools: ToolMessage 생성
        else think_tool 호출
            ResearcherTools->>ResearcherTools: 전략적 사고 기록
        else ResearchComplete 호출
            ResearcherTools->>Compress: compress_research 실행
        end
        
        alt 계속 연구 필요
            ResearcherTools->>ResearcherNode: researcher로 복귀
        else 연구 완료 또는 최대 반복
            ResearcherTools->>Compress: compress_research 실행
        end
    end
    
    Compress->>Compress: LLM으로 연구 결과 압축
    Compress->>Researcher: compressed_research, raw_notes 반환
    Researcher->>Supervisor: 연구 결과 반환
```

## 주요 노드 설명

### 1. clarify_with_user
- **목적**: 사용자 입력 분석 및 명확화 질문 필요 여부 판단
- **조건부 라우팅**: 
  - `allow_clarification=false` → 바로 `write_research_brief`로 이동
  - `need_clarification=true` → END (사용자 응답 대기)
  - `need_clarification=false` → `write_research_brief`로 이동

### 2. write_research_brief
- **목적**: 사용자 메시지를 구조화된 연구 브리프로 변환
- **출력**: `ResearchQuestion` (research_brief)
- **다음 단계**: `research_supervisor` 시작 및 supervisor_messages 초기화

### 3. supervisor (Supervisor Subgraph)
- **목적**: 연구 전략 수립 및 연구자들에게 작업 위임
- **도구**:
  - `ConductResearch`: 연구 작업 위임 (병렬 실행)
  - `ResearchComplete`: 연구 완료 신호
  - `think_tool`: 전략적 사고
- **종료 조건**:
  - `ResearchComplete` 호출
  - 최대 반복 횟수 초과 (`max_researcher_iterations`)
  - 토큰 제한 초과

### 4. researcher (Researcher Subgraph)
- **목적**: 특정 주제에 대한 집중 연구 수행
- **도구**: 검색 도구 (Tavily, Web Search, MCP), `think_tool`, `ResearchComplete`
- **종료 조건**:
  - `ResearchComplete` 호출
  - 최대 반복 횟수 초과 (`max_react_tool_calls`)
  - 도구 호출 없음

### 5. compress_research
- **목적**: 연구 결과를 압축하고 요약
- **모델**: `compression_model` 사용
- **출력**: `compressed_research`, `raw_notes`

### 6. final_report_generation
- **목적**: 모든 연구 결과를 통합하여 최종 보고서 생성
- **모델**: `final_report_model` 사용
- **재시도 로직**: 토큰 제한 초과 시 점진적 트렁케이션

## 병렬 처리

- **Supervisor의 ConductResearch**: 최대 `max_concurrent_research_units` 개의 연구 작업을 `asyncio.gather`로 병렬 실행
- **Researcher의 도구 호출**: 여러 도구 호출을 `asyncio.gather`로 병렬 실행

## 상태 관리

- **AgentState**: 메인 그래프 상태 (messages, research_brief, notes, final_report)
- **SupervisorState**: Supervisor 서브그래프 상태 (supervisor_messages, research_iterations)
- **ResearcherState**: Researcher 서브그래프 상태 (researcher_messages, tool_call_iterations)
- **override_reducer**: 상태 값 교체를 위한 리듀서 (누적 대신 덮어쓰기)
