# RAG Agent 통합 전략

이 문서는 Open Deep Research 시스템에 RAG(Retrieval-Augmented Generation) Agent를 통합하는 상세한 전략을 설명합니다. 2025년 최신 LangGraph 및 벡터 데이터베이스 통합 모범 사례를 기반으로 작성되었습니다.

## 목차

1. [개요](#개요)
2. [아키텍처 설계](#아키텍처-설계)
3. [구현 상세](#구현-상세)
4. [벡터 데이터베이스 선택 및 설정](#벡터-데이터베이스-선택-및-설정)
5. [통합 전략](#통합-전략)
6. [코드 구현 가이드](#코드-구현-가이드)
7. [모범 사례 및 고려사항](#모범-사례-및-고려사항)

---

## 개요

### RAG Agent의 목적

RAG Agent는 내부 지식베이스(벡터 데이터베이스)에서 정보를 검색하여 연구를 수행하는 전용 서브그래프입니다. 기존 `researcher_subgraph`가 웹 검색을 통해 외부 정보를 수집하는 것과 달리, RAG Agent는 조직 내부의 구조화된 문서, 지식베이스, 이전 연구 결과 등을 활용합니다.

### 통합 목표

1. **병렬 연구 지원**: Supervisor가 웹 검색(`ConductResearch`)과 RAG 검색(`ConductRAGResearch`)을 동시에 활용
2. **하이브리드 연구**: 외부 웹 정보와 내부 지식베이스를 결합한 종합적 연구
3. **기존 아키텍처 유지**: `researcher_subgraph`와 동일한 패턴으로 구현하여 일관성 유지
4. **유연한 구성**: 벡터 데이터베이스 타입과 설정을 유연하게 선택 가능

---

## 아키텍처 설계

### 전체 그래프 구조

```
Main Graph (deep_researcher)
├── clarify_with_user
├── write_research_brief
├── research_supervisor (Supervisor Subgraph)
│   ├── supervisor
│   └── supervisor_tools
│       ├── [병렬] ConductResearch → researcher_subgraph
│       └── [병렬] ConductRAGResearch → rag_agent_subgraph  ← NEW
└── final_report_generation
```

### RAG Agent 서브그래프 구조

```
rag_agent_subgraph:
    START
      ↓
    rag_agent (벡터 검색 수행 및 LLM 응답 생성)
      ↓
    rag_agent_tools (검색 도구 실행)
      ↓
    [조건부] rag_agent (계속 연구) 또는 compress_rag_research (압축)
      ↓
    compress_rag_research (결과 압축 및 요약)
      ↓
    END
```

### 기존 Researcher와의 차이점

| 구분 | researcher_subgraph | rag_agent_subgraph |
|------|-------------------|-------------------|
| **검색 방식** | 웹 검색 (Tavily, OpenAI, Anthropic) | 벡터 유사도 검색 |
| **데이터 소스** | 인터넷 | 내부 벡터 데이터베이스 |
| **도구** | `tavily_search`, `web_search`, MCP | `rag_search` (벡터 검색) |
| **상태** | `ResearcherState` | `RAGAgentState` |
| **출력** | `compressed_research` | `compressed_research` (동일) |

---

## 구현 상세

**중요**: RAG 관련 코드는 주로 `src/open_deep_research/rag.py`에 집중되어 있습니다. 필요한 경우만 다른 파일에 최소한의 변경이 추가되었습니다.

### 1. RAG 관련 정의 (`rag.py`)

모든 RAG 관련 코드는 `rag.py` 모듈에 포함되어 있습니다:

#### RAGConfig (설정 모델)

```python
class RAGConfig(BaseModel):
    """RAG agent configuration for vector database integration."""
    vector_store_type: Literal["chroma", "pinecone", "weaviate", "qdrant", "faiss", "pgvector"]
    vector_store_path: Optional[str]
    collection_name: Optional[str] = "documents"
    embedding_model: str = "openai:text-embedding-3-small"
    top_k: int = 5
    similarity_threshold: Optional[float] = None
```

#### ConductRAGResearch 구조화된 출력

`state.py`에 최소한의 정의만 추가됨 (Supervisor가 사용):

```python
class ConductRAGResearch(BaseModel):
    """Call this tool to conduct RAG-based research from vector database."""
    research_topic: str = Field(...)
    retrieval_query: Optional[str] = Field(default=None, ...)
```

**설명**:
- `research_topic`: 연구할 주제 (상세한 설명 필요)
- `retrieval_query`: 벡터 검색용 쿼리 (선택사항, `research_topic`과 다를 수 있음)
  - 예: 연구 주제는 "Q3 2024 전략 문서 분석"이지만, 검색 쿼리는 "Q3 2024 strategy document"로 다르게 설정 가능

#### RAGAgentState 정의 (`rag.py`)

```python
class RAGAgentState(TypedDict):
    """State for RAG agent conducting research from vector database."""
    
    rag_agent_messages: Annotated[list[MessageLikeRepresentation], operator.add]
    tool_call_iterations: int = 0
    research_topic: str
    retrieval_query: Optional[str] = None  # 벡터 검색용 쿼리
    compressed_research: str
    raw_notes: Annotated[list[str], override_reducer] = []
```

**설명**:
- `rag_agent_messages`: RAG Agent의 대화 기록 (도구 호출 및 응답 포함)
- `tool_call_iterations`: 도구 호출 반복 횟수 (최대 `max_react_tool_calls` 제한)
- `research_topic`: Supervisor로부터 받은 연구 주제
- `retrieval_query`: 벡터 검색에 사용할 쿼리 (없으면 `research_topic` 사용)
- `compressed_research`: 압축된 연구 결과
- `raw_notes`: 원시 노트 (압축 전 모든 정보)

#### RAGAgentOutputState 정의

```python
class RAGAgentOutputState(BaseModel):
    """Output state from RAG agent."""
    
    compressed_research: str
    raw_notes: Annotated[list[str], override_reducer] = []
```

**참고**: `ResearcherOutputState`와 동일한 구조이므로 재사용 가능하지만, 명확성을 위해 별도 정의 권장

---

### 2. 설정 통합 (`configuration.py`)

`configuration.py`에는 `RAGConfig`를 import하고 `Configuration` 모델에 통합만 추가됨:

```python
# Import RAGConfig from rag module
from open_deep_research.rag import RAGConfig

class Configuration(BaseModel):
    # ... 기존 필드들 ...
    
    # RAG Configuration
    rag_config: Optional[RAGConfig] = Field(
        default=None,
        optional=True,
        metadata={
            "x_oap_ui_config": {
                "type": "object",
                "description": "RAG agent configuration for vector database integration"
            }
        }
    )
```

**참고**: `RAGConfig` 모델 자체는 `rag.py`에 정의되어 있습니다.

---

### 3. RAG 검색 도구 및 벡터 스토어 유틸리티 (`rag.py`)

#### 벡터 스토어 초기화 헬퍼

```python
from langchain_community.vectorstores import (
    Chroma,
    Pinecone,
    Weaviate,
    Qdrant,
    FAISS,
)
from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings

def get_vector_store(rag_config: RAGConfig, config: RunnableConfig):
    """Initialize and return vector store based on configuration."""
    
    # Embedding 모델 초기화
    embedding_model = get_embedding_model(rag_config, config)
    
    vector_store_type = rag_config.vector_store_type
    vector_store_path = rag_config.vector_store_path
    collection_name = rag_config.collection_name or "documents"
    
    if vector_store_type == "chroma":
        if not vector_store_path:
            vector_store_path = "./chroma_db"  # 기본 경로
        return Chroma(
            persist_directory=vector_store_path,
            collection_name=collection_name,
            embedding_function=embedding_model
        )
    
    elif vector_store_type == "pinecone":
        if not vector_store_path:
            raise ValueError("Pinecone requires connection URL in vector_store_path")
        # Pinecone 연결 설정 (vector_store_path에 API key 포함 가능)
        return Pinecone.from_existing_index(
            index_name=collection_name,
            embedding=embedding_model
        )
    
    elif vector_store_type == "weaviate":
        if not vector_store_path:
            raise ValueError("Weaviate requires connection URL in vector_store_path")
        return Weaviate.from_existing_index(
            weaviate_url=vector_store_path,
            index_name=collection_name,
            embedding=embedding_model
        )
    
    elif vector_store_type == "qdrant":
        if not vector_store_path:
            raise ValueError("Qdrant requires connection URL in vector_store_path")
        return Qdrant.from_existing_index(
            url=vector_store_path,
            collection_name=collection_name,
            embedding=embedding_model
        )
    
    elif vector_store_type == "faiss":
        if not vector_store_path:
            raise ValueError("FAISS requires local path in vector_store_path")
        return FAISS.load_local(
            folder_path=vector_store_path,
            embeddings=embedding_model,
            allow_dangerous_deserialization=True
        )
    
    elif vector_store_type == "pgvector":
        if not vector_store_path:
            raise ValueError("pgvector requires PostgreSQL connection string in vector_store_path")
        return PGVector.from_existing_index(
            embedding=embedding_model,
            connection=vector_store_path,
            table_name=collection_name
        )
    
    else:
        raise ValueError(f"Unsupported vector store type: {vector_store_type}")

def get_embedding_model(rag_config: RAGConfig, config: RunnableConfig):
    """Initialize embedding model based on configuration."""
    
    embedding_model_str = rag_config.embedding_model
    provider, model_name = embedding_model_str.split(":", 1)
    
    api_key = get_api_key_for_model(embedding_model_str, config)
    
    if provider == "openai":
        return OpenAIEmbeddings(
            model=model_name,
            openai_api_key=api_key
        )
    elif provider == "huggingface":
        # HuggingFace 임베딩 모델 (로컬 실행)
        return HuggingFaceEmbeddings(model_name=model_name)
    else:
        raise ValueError(f"Unsupported embedding provider: {provider}")
```

#### RAG 검색 도구

```python
@tool(description="Search internal knowledge base using vector similarity. Use this tool to retrieve relevant documents from the vector database based on semantic similarity to your query.")
async def rag_search(
    query: str,
    top_k: Annotated[int, InjectedToolArg] = 5,
    config: RunnableConfig = None
) -> str:
    """Search internal knowledge base using vector similarity.
    
    Args:
        query: Search query for vector similarity search
        top_k: Number of documents to retrieve (default from config)
        config: Runtime configuration for RAG settings
        
    Returns:
        Formatted string containing retrieved documents with metadata
    """
    try:
        configurable = Configuration.from_runnable_config(config)
        
        if not configurable.rag_config:
            return "Error: RAG configuration not found. Please configure RAG settings in the configuration."
        
        # 벡터 스토어 및 임베딩 모델 초기화
        vector_store = get_vector_store(configurable.rag_config, config)
        embedding_model = get_embedding_model(configurable.rag_config, config)
        
        # 쿼리 임베딩 생성
        query_embedding = await embedding_model.aembed_query(query)
        
        # 유사도 검색 수행
        top_k = configurable.rag_config.top_k if top_k == 5 else top_k
        results = await vector_store.asimilarity_search_with_score(
            query,
            k=top_k
        )
        
        # 유사도 임계값 필터링 (설정된 경우)
        if configurable.rag_config.similarity_threshold is not None:
            results = [
                (doc, score) for doc, score in results
                if score >= configurable.rag_config.similarity_threshold
            ]
        
        if not results:
            return f"No relevant documents found in knowledge base for query: '{query}'. Try rephrasing your query or using web search instead."
        
        # 결과 포맷팅
        formatted_output = f"RAG Search results from knowledge base (query: '{query}'):\n\n"
        
        for i, (doc, score) in enumerate(results, 1):
            formatted_output += f"\n--- DOCUMENT {i} (Similarity: {score:.3f}) ---\n"
            
            # 메타데이터 포함
            if doc.metadata:
                if "source" in doc.metadata:
                    formatted_output += f"Source: {doc.metadata['source']}\n"
                if "title" in doc.metadata:
                    formatted_output += f"Title: {doc.metadata['title']}\n"
                if "date" in doc.metadata:
                    formatted_output += f"Date: {doc.metadata['date']}\n"
            
            formatted_output += f"\nContent:\n{doc.page_content}\n"
            formatted_output += "\n" + "-" * 80 + "\n"
        
        return formatted_output
        
    except Exception as e:
        return f"Error performing RAG search: {str(e)}. Please try web search instead or check your RAG configuration."
```

---

### 4. RAG Agent 서브그래프 구현 (`rag.py`)

모든 RAG Agent 노드와 서브그래프는 `rag.py`에 구현되어 있습니다:

#### rag_agent 노드

```python
async def rag_agent(state: RAGAgentState, config: RunnableConfig) -> Command[Literal["rag_agent_tools"]]:
    """RAG agent that conducts research using vector database.
    
    This agent is given a specific research topic by the supervisor and uses
    vector similarity search to retrieve relevant documents from the knowledge base.
    
    Args:
        state: Current RAG agent state with messages and topic context
        config: Runtime configuration with model settings and RAG configuration
        
    Returns:
        Command to proceed to rag_agent_tools for tool execution
    """
    # Step 1: Load configuration and validate RAG availability
    configurable = Configuration.from_runnable_config(config)
    rag_agent_messages = state.get("rag_agent_messages", [])
    
    if not configurable.rag_config:
        raise ValueError(
            "RAG configuration not found. Please configure RAG settings to use RAG agent."
        )
    
    # Step 2: Configure the RAG agent model with tools
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"]
    }
    
    # RAG 전용 도구: rag_search, think_tool, ResearchComplete
    rag_tools = [rag_search, think_tool, ResearchComplete]
    
    # Prepare system prompt with RAG context
    rag_prompt = rag_system_prompt.format(
        date=get_today_str(),
        top_k=configurable.rag_config.top_k,
        vector_store_type=configurable.rag_config.vector_store_type
    )
    
    # Configure model with tools, retry logic, and settings
    research_model = (
        configurable_model
        .bind_tools(rag_tools)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(research_model_config)
    )
    
    # Step 3: Generate RAG agent response with system context
    messages = [SystemMessage(content=rag_prompt)] + rag_agent_messages
    response = await research_model.ainvoke(messages)
    
    # Step 4: Update state and proceed to tool execution
    return Command(
        goto="rag_agent_tools",
        update={
            "rag_agent_messages": [response],
            "tool_call_iterations": state.get("tool_call_iterations", 0) + 1
        }
    )
```

#### rag_agent_tools 노드

```python
async def rag_agent_tools(state: RAGAgentState, config: RunnableConfig) -> Command[Literal["rag_agent", "compress_rag_research"]]:
    """Execute tools called by the RAG agent.
    
    This function handles RAG agent tool calls:
    1. rag_search - Vector similarity search from knowledge base
    2. think_tool - Strategic reflection
    3. ResearchComplete - Signals completion of RAG research task
    
    Args:
        state: Current RAG agent state with messages and iteration count
        config: Runtime configuration with research limits and RAG settings
        
    Returns:
        Command to either continue RAG research loop or proceed to compression
    """
    # Step 1: Extract current state and check early exit conditions
    configurable = Configuration.from_runnable_config(config)
    rag_agent_messages = state.get("rag_agent_messages", [])
    most_recent_message = rag_agent_messages[-1]
    
    # Early exit if no tool calls were made
    if not most_recent_message.tool_calls:
        return Command(goto="compress_rag_research")
    
    # Step 2: Execute tool calls
    rag_tools = [rag_search, think_tool, ResearchComplete]
    tools_by_name = {tool.name: tool for tool in rag_tools}
    
    # Execute all tool calls in parallel
    tool_calls = most_recent_message.tool_calls
    tool_execution_tasks = [
        execute_tool_safely(tools_by_name[tool_call["name"]], tool_call["args"], config)
        for tool_call in tool_calls
    ]
    observations = await asyncio.gather(*tool_execution_tasks)
    
    # Create tool messages from execution results
    tool_outputs = [
        ToolMessage(
            content=observation,
            name=tool_call["name"],
            tool_call_id=tool_call["id"]
        )
        for observation, tool_call in zip(observations, tool_calls)
    ]
    
    # Step 3: Check late exit conditions (after processing tools)
    exceeded_iterations = state.get("tool_call_iterations", 0) >= configurable.max_react_tool_calls
    research_complete_called = any(
        tool_call["name"] == "ResearchComplete"
        for tool_call in most_recent_message.tool_calls
    )
    
    if exceeded_iterations or research_complete_called:
        # End research and proceed to compression
        return Command(
            goto="compress_rag_research",
            update={"rag_agent_messages": tool_outputs}
        )
    
    # Continue research loop with tool results
    return Command(
        goto="rag_agent",
        update={"rag_agent_messages": tool_outputs}
    )
```

#### compress_rag_research 노드

```python
async def compress_rag_research(state: RAGAgentState, config: RunnableConfig):
    """Compress and synthesize RAG research findings into a concise summary.
    
    This function takes all the RAG research findings, tool outputs, and AI messages
    and distills them into a clean, comprehensive summary.
    
    Args:
        state: Current RAG agent state with accumulated research messages
        config: Runtime configuration with compression model settings
        
    Returns:
        Dictionary containing compressed research summary and raw notes
    """
    # Step 1: Configure the compression model
    configurable = Configuration.from_runnable_config(config)
    synthesizer_model = configurable_model.with_config({
        "model": configurable.compression_model,
        "max_tokens": configurable.compression_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.compression_model, config),
        "tags": ["langsmith:nostream"]
    })
    
    # Step 2: Prepare messages for compression
    rag_agent_messages = state.get("rag_agent_messages", [])
    rag_agent_messages.append(HumanMessage(content=compress_research_simple_human_message))
    
    # Step 3: Attempt compression with retry logic
    synthesis_attempts = 0
    max_attempts = 3
    
    while synthesis_attempts < max_attempts:
        try:
            compression_prompt = compress_research_system_prompt.format(date=get_today_str())
            messages = [SystemMessage(content=compression_prompt)] + rag_agent_messages
            
            response = await synthesizer_model.ainvoke(messages)
            
            # Extract raw notes from all tool and AI messages
            raw_notes_content = "\n".join([
                str(message.content)
                for message in filter_messages(rag_agent_messages, include_types=["tool", "ai"])
            ])
            
            return {
                "compressed_research": str(response.content),
                "raw_notes": [raw_notes_content]
            }
            
        except Exception as e:
            synthesis_attempts += 1
            
            if is_token_limit_exceeded(e, configurable.research_model):
                rag_agent_messages = remove_up_to_last_ai_message(rag_agent_messages)
                continue
            
            continue
    
    # Return error result if all attempts failed
    raw_notes_content = "\n".join([
        str(message.content)
        for message in filter_messages(rag_agent_messages, include_types=["tool", "ai"])
    ])
    
    return {
        "compressed_research": "Error synthesizing RAG research report: Maximum retries exceeded",
        "raw_notes": [raw_notes_content]
    }
```

#### RAG Agent 서브그래프 빌드

```python
# RAG Agent Subgraph Construction
rag_agent_builder = StateGraph(
    RAGAgentState,
    output=RAGAgentOutputState,
    config_schema=Configuration
)

rag_agent_builder.add_node("rag_agent", rag_agent)
rag_agent_builder.add_node("rag_agent_tools", rag_agent_tools)
rag_agent_builder.add_node("compress_rag_research", compress_rag_research)

rag_agent_builder.add_edge(START, "rag_agent")
rag_agent_builder.add_edge("compress_rag_research", END)

rag_agent_subgraph = rag_agent_builder.compile()
```

---

### 5. Supervisor 통합 (`deep_researcher.py`)

Supervisor에 RAG 지원을 추가하려면 `deep_researcher.py`에 최소한의 변경이 필요합니다:

#### supervisor 노드 수정

```python
from open_deep_research.state import ConductRAGResearch

async def supervisor(state: SupervisorState, config: RunnableConfig) -> Command[Literal["supervisor_tools"]]:
    # ... 기존 코드 ...
    
    # Available tools: research delegation, RAG research delegation, completion signaling, and strategic thinking
    lead_researcher_tools = [ConductResearch, ConductRAGResearch, ResearchComplete, think_tool]
    
    # ... 나머지 코드 동일 ...
```

#### supervisor_tools 노드 수정

```python
async def supervisor_tools(state: SupervisorState, config: RunnableConfig) -> Command[Literal["supervisor", "__end__"]]:
    # ... 기존 코드 (think_tool 처리) ...
    
    # Handle ConductRAGResearch calls (RAG research delegation)
    conduct_rag_research_calls = [
        tool_call for tool_call in most_recent_message.tool_calls
        if tool_call["name"] == "ConductRAGResearch"
    ]
    
    if conduct_rag_research_calls:
        try:
            # Limit concurrent research units
            allowed_rag_calls = conduct_rag_research_calls[:configurable.max_concurrent_research_units]
            overflow_rag_calls = conduct_rag_research_calls[configurable.max_concurrent_research_units:]
            
            # Execute RAG research tasks in parallel
            rag_research_tasks = [
                rag_agent_subgraph.ainvoke({
                    "rag_agent_messages": [
                        HumanMessage(content=tool_call["args"]["research_topic"])
                    ],
                    "research_topic": tool_call["args"]["research_topic"],
                    "retrieval_query": tool_call["args"].get("retrieval_query")
                }, config)
                for tool_call in allowed_rag_calls
            ]
            
            rag_tool_results = await asyncio.gather(*rag_research_tasks)
            
            # Create tool messages with RAG research results
            for observation, tool_call in zip(rag_tool_results, allowed_rag_calls):
                all_tool_messages.append(ToolMessage(
                    content=observation.get("compressed_research", "Error synthesizing RAG research report: Maximum retries exceeded"),
                    name=tool_call["name"],
                    tool_call_id=tool_call["id"]
                ))
            
            # Handle overflow RAG calls
            for overflow_call in overflow_rag_calls:
                all_tool_messages.append(ToolMessage(
                    content=f"Error: Did not run this RAG research as you have already exceeded the maximum number of concurrent research units. Please try again with {configurable.max_concurrent_research_units} or fewer research units.",
                    name="ConductRAGResearch",
                    tool_call_id=overflow_call["id"]
                ))
            
            # Aggregate raw notes from RAG research results
            rag_raw_notes_concat = "\n".join([
                "\n".join(observation.get("raw_notes", []))
                for observation in rag_tool_results
            ])
            
            if rag_raw_notes_concat:
                update_payload["raw_notes"] = update_payload.get("raw_notes", []) + [rag_raw_notes_concat]
                
        except Exception as e:
            if is_token_limit_exceeded(e, configurable.research_model) or True:
                return Command(
                    goto=END,
                    update={
                        "notes": get_notes_from_tool_calls(supervisor_messages),
                        "research_brief": state.get("research_brief", "")
                    }
                )
    
    # ... 나머지 코드 (ConductResearch 처리 등) ...
```

---

### 6. 프롬프트 (`rag.py`)

RAG 시스템 프롬프트는 `rag.py`에 정의되어 있습니다:

```python
rag_system_prompt = """You are a specialized RAG (Retrieval-Augmented Generation) research agent...
"""
```

**참고**: `rag_system_prompt`는 `rag.py` 모듈 내에서 사용되며, 다른 모듈에서 직접 import할 필요는 없습니다.

#### Supervisor 프롬프트 업데이트 (`prompts.py` - 선택사항)

`lead_researcher_prompt`에 RAG 사용 가이드라인 추가:

```python
lead_researcher_prompt = """You are a research supervisor. Your job is to conduct research by calling the "ConductResearch" or "ConductRAGResearch" tools. For context, today's date is {date}.

**Available Tools:**
1. **ConductResearch**: Delegate web-based research tasks using external search APIs (Tavily, OpenAI, Anthropic)
2. **ConductRAGResearch**: Delegate RAG-based research tasks using internal knowledge base (vector database)
3. **ResearchComplete**: Signal that research is complete
4. **think_tool**: Strategic reflection and planning

**CRITICAL: Use think_tool before calling ConductResearch or ConductRAGResearch to plan your approach, and after each call to assess progress. Do not call think_tool with any other tools in parallel.**

**When to use ConductResearch (Web Search):**
- Current events and news
- Public information and external sources
- Information not available in internal knowledge base
- Real-time data and updates

**When to use ConductRAGResearch (Vector Database):**
- Internal documents and proprietary information
- Historical data and organizational knowledge
- Structured information stored in knowledge base
- Information that may be outdated or not publicly available

**Research Strategy:**
1. **Analyze the research brief** - Understand what information is needed
2. **Determine research type** - Does this require web search, RAG search, or both?
3. **Plan research approach** - Use think_tool to plan before delegating
4. **Delegate tasks** - Use ConductResearch or ConductRAGResearch to delegate to sub-agents
5. **Assess progress** - Use think_tool after each research round to evaluate findings
6. **Complete research** - Call ResearchComplete when satisfied with findings

**Parallel Research:**
- You can call multiple ConductResearch or ConductRAGResearch tools in parallel (up to {max_concurrent_research_units} concurrent units)
- Each call spawns a dedicated research agent for that specific topic
- Sub-agents work independently and cannot see each other's work
- When calling ConductResearch or ConductRAGResearch, provide complete standalone instructions

**Limitations:**
- Maximum {max_researcher_iterations} research iterations
- Limit tool calls - Always stop after {max_researcher_iterations} tool calls to ConductResearch, ConductRAGResearch, and think_tool if you cannot find the right sources

Before you call ConductResearch or ConductRAGResearch tool call, use think_tool to plan your approach:
- Which research type is most appropriate (web search vs RAG)?
- What specific topics need to be researched?
- How should research be broken down into parallel tasks?
- What information gaps need to be filled?

**Example Research Breakdown:**
- *Example*: "Research Q3 2024 strategy" → Use 2 sub-agents with ConductRAGResearch (one for strategy docs, one for Q3 results)
- *Example*: "Current market trends" → Use ConductResearch for web search
- *Example*: "Compare our Q3 2024 strategy with Q4 2024 strategy" → Use 2 sub-agents with ConductRAGResearch

**Important Notes:**
- Each ConductResearch or ConductRAGResearch call spawns a dedicated research agent for that specific topic
- When calling ConductResearch or ConductRAGResearch, provide complete standalone instructions - sub-agents can't see other agents' work
- Use think_tool strategically to plan and reflect, but not in parallel with other tools
- Call ResearchComplete when you have gathered sufficient information to answer the research brief"""
```

---

## 벡터 데이터베이스 선택 및 설정

### 지원되는 벡터 데이터베이스

#### 1. Chroma (권장 - 개발/소규모 프로덕션)

**특징**:
- 오픈소스, 간단한 설정
- 로컬 파일 시스템 또는 메모리 저장
- Python 네이티브 통합

**설정 예시**:
```python
rag_config = RAGConfig(
    vector_store_type="chroma",
    vector_store_path="./chroma_db",  # 로컬 경로
    collection_name="documents",
    embedding_model="openai:text-embedding-3-small",
    top_k=5
)
```

**장점**: 빠른 시작, 무료, 로컬 실행
**단점**: 대규모 데이터에 부적합, 확장성 제한

#### 2. Pinecone (클라우드 프로덕션)

**특징**:
- 관리형 서비스, 높은 확장성
- 빠른 검색 성능
- 자동 인덱싱 및 최적화

**설정 예시**:
```python
rag_config = RAGConfig(
    vector_store_type="pinecone",
    vector_store_path="your-pinecone-api-key",  # API key 또는 연결 정보
    collection_name="documents",
    embedding_model="openai:text-embedding-3-small",
    top_k=5
)
```

**장점**: 확장성, 성능, 관리 편의성
**단점**: 비용, 외부 의존성

#### 3. Weaviate (하이브리드 검색)

**특징**:
- 벡터 검색 + 키워드 검색 하이브리드
- 내장 ML 기능
- GraphQL API

**설정 예시**:
```python
rag_config = RAGConfig(
    vector_store_type="weaviate",
    vector_store_path="http://localhost:8080",  # Weaviate 서버 URL
    collection_name="Document",
    embedding_model="openai:text-embedding-3-small",
    top_k=5
)
```

**장점**: 하이브리드 검색, 유연한 쿼리
**단점**: 설정 복잡도, 자체 호스팅 필요

#### 4. Qdrant (프로덕션급)

**특징**:
- 고급 필터링 기능
- RESTful API
- 클라우드 및 자체 호스팅 지원

**설정 예시**:
```python
rag_config = RAGConfig(
    vector_store_type="qdrant",
    vector_store_path="http://localhost:6333",  # Qdrant 서버 URL
    collection_name="documents",
    embedding_model="openai:text-embedding-3-small",
    top_k=5
)
```

**장점**: 강력한 필터링, 프로덕션 준비
**단점**: 설정 복잡도

#### 5. FAISS (로컬/대규모)

**특징**:
- Facebook AI Similarity Search
- 로컬 실행, 빠른 검색
- 대규모 데이터셋에 최적화

**설정 예시**:
```python
rag_config = RAGConfig(
    vector_store_type="faiss",
    vector_store_path="./faiss_index",  # 로컬 경로
    collection_name="documents",
    embedding_model="openai:text-embedding-3-small",
    top_k=5
)
```

**장점**: 빠른 검색, 대규모 데이터 지원
**단점**: 영속성 관리 필요, 메모리 사용량

#### 6. PostgreSQL (pgvector) - SQL 통합

**특징**:
- PostgreSQL 확장으로 벡터 검색
- SQL 기반 쿼리
- 기존 PostgreSQL 인프라 활용

**설정 예시**:
```python
rag_config = RAGConfig(
    vector_store_type="pgvector",
    vector_store_path="postgresql://user:password@localhost/dbname",  # PostgreSQL 연결 문자열
    collection_name="documents",
    embedding_model="openai:text-embedding-3-small",
    top_k=5
)
```

**장점**: SQL 통합, 기존 인프라 활용
**단점**: PostgreSQL 의존성, 벡터 전용 DB 대비 성능

---

## 통합 전략

### 1. 점진적 통합 접근

#### Phase 1: 기본 RAG Agent 구현
- RAG Agent 서브그래프 생성
- Chroma를 기본 벡터 스토어로 사용
- Supervisor에 `ConductRAGResearch` 도구 추가

#### Phase 2: 벡터 스토어 확장
- 여러 벡터 스토어 타입 지원
- 설정 기반 동적 초기화

#### Phase 3: 하이브리드 연구 최적화
- Supervisor가 웹 검색과 RAG 검색을 지능적으로 선택
- 결과 통합 및 중복 제거

### 2. Supervisor의 연구 타입 선택 로직

Supervisor는 다음을 고려하여 연구 타입을 선택해야 합니다:

1. **내부 정보 필요성**: 조직 내부 문서, 이전 연구 결과 등 → RAG
2. **최신 정보 필요성**: 현재 이벤트, 뉴스 등 → Web Search
3. **하이브리드 접근**: 둘 다 필요한 경우 병렬 실행

### 3. 결과 통합

`final_report_generation` 노드에서:
- 웹 검색 결과와 RAG 검색 결과를 모두 수집
- 소스 구분 (웹 소스 vs 내부 지식베이스)
- 중복 정보 제거 및 통합

---

## 코드 구현 가이드

### 코드 구조

**주요 파일**: `src/open_deep_research/rag.py`
- 모든 RAG 관련 코드가 이 파일에 집중되어 있습니다
- `RAGConfig`, `RAGAgentState`, `RAGAgentOutputState`, 벡터 스토어 유틸리티, RAG 검색 도구, RAG Agent 노드 및 서브그래프가 모두 포함됩니다

**최소 변경 파일**:
- `state.py`: `ConductRAGResearch` 구조화된 출력만 추가 (Supervisor가 사용)
- `configuration.py`: `RAGConfig` import 및 `Configuration`에 통합만 추가
- `deep_researcher.py`: Supervisor에 `ConductRAGResearch` 도구 바인딩 및 처리 로직 추가 (선택사항)

### 필수 의존성 추가

`pyproject.toml`에 벡터 스토어 관련 패키지 추가:

```toml
dependencies = [
    # ... 기존 의존성 ...
    "langchain-community>=0.3.9",  # 벡터 스토어 지원
    "chromadb>=0.4.0",  # Chroma
    "pinecone-client>=3.0.0",  # Pinecone (선택)
    "weaviate-client>=4.0.0",  # Weaviate (선택)
    "qdrant-client>=1.7.0",  # Qdrant (선택)
    "faiss-cpu>=1.7.4",  # FAISS (선택, GPU는 faiss-gpu)
    "langchain-postgres>=0.0.4",  # pgvector (선택)
    "psycopg2-binary>=2.9.0",  # PostgreSQL 연결 (pgvector용)
]
```

### 구현 순서

1. **RAG 모듈 확인** (`rag.py`)
   - 모든 RAG 관련 코드가 이미 포함되어 있는지 확인
   - `RAGConfig`, `RAGAgentState`, `RAGAgentOutputState` 확인
   - 벡터 스토어 유틸리티 및 RAG 검색 도구 확인
   - RAG Agent 노드 및 서브그래프 확인

2. **상태 정의** (`state.py`)
   - `ConductRAGResearch` 추가 (Supervisor가 사용)

3. **설정 통합** (`configuration.py`)
   - `RAGConfig` import 추가
   - `Configuration`에 `rag_config` 필드 추가

4. **Supervisor 통합** (`deep_researcher.py` - 선택사항)
   - `supervisor` 노드에 `ConductRAGResearch` 도구 바인딩
   - `supervisor_tools` 노드에 RAG 호출 처리 로직 추가
   - `get_rag_agent_subgraph()` import 및 사용

---

## 모범 사례 및 고려사항

### 1. 벡터 데이터베이스 선택 가이드

**소규모 프로젝트 (< 10K 문서)**:
- Chroma 또는 FAISS (로컬)

**중규모 프로젝트 (10K - 1M 문서)**:
- Pinecone (클라우드) 또는 Qdrant (자체 호스팅)

**대규모 프로젝트 (> 1M 문서)**:
- Pinecone 또는 Weaviate (클러스터링)

**기존 PostgreSQL 인프라 활용**:
- pgvector

### 2. 임베딩 모델 선택

**OpenAI 임베딩**:
- `text-embedding-3-small`: 비용 효율적, 빠름
- `text-embedding-3-large`: 높은 정확도, 느림

**HuggingFace 임베딩**:
- 로컬 실행, 비용 없음
- 예: `sentence-transformers/all-MiniLM-L6-v2`

### 3. 문서 전처리

벡터 데이터베이스에 문서를 저장하기 전:

1. **청킹**: `RecursiveCharacterTextSplitter` 사용
   - 청크 크기: 500-1000 토큰
   - 오버랩: 50-100 토큰

2. **메타데이터 추가**:
   - `source`: 문서 출처
   - `title`: 문서 제목
   - `date`: 문서 날짜
   - `type`: 문서 유형

3. **임베딩 생성**: 선택한 임베딩 모델로 벡터화

### 4. 성능 최적화

1. **임베딩 캐싱**: 동일한 쿼리 재사용 시 캐시 활용
2. **병렬 검색**: 여러 쿼리를 `asyncio.gather`로 병렬 실행
3. **유사도 임계값**: 낮은 유사도 문서 필터링
4. **청크 크기 조정**: 검색 정확도와 성능 균형

### 5. 에러 처리

1. **벡터 스토어 연결 실패**: 명확한 에러 메시지 및 대체 방안 제시
2. **검색 결과 없음**: 웹 검색으로 대체 제안
3. **임베딩 모델 실패**: 재시도 로직 및 폴백

### 6. 보안 고려사항

1. **API 키 관리**: 환경 변수 또는 안전한 키 관리 시스템 사용
2. **벡터 스토어 접근 제어**: 인증 및 권한 관리
3. **민감 정보 필터링**: 벡터 데이터베이스에 저장 전 민감 정보 제거

### 7. 모니터링 및 디버깅

1. **검색 쿼리 로깅**: 어떤 쿼리가 사용되었는지 추적
2. **유사도 점수 모니터링**: 검색 품질 평가
3. **검색 결과 샘플링**: 실제 검색된 문서 확인

---

## 결론

이 전략을 통해 RAG Agent를 Deep Researcher 시스템에 자연스럽게 통합할 수 있습니다. 기존 `researcher_subgraph`와 병렬로 실행되며, Supervisor가 상황에 맞게 적절한 연구 방식을 선택할 수 있습니다. 이를 통해 내부 지식베이스와 외부 웹 정보를 모두 활용한 종합적인 연구가 가능해집니다.

### 코드 구조 요약

- **주요 파일**: `src/open_deep_research/rag.py`
  - 모든 RAG 관련 코드가 이 파일에 집중되어 있습니다
  - 독립적으로 사용 가능하며, 다른 모듈과의 의존성을 최소화했습니다

- **최소 변경 파일**:
  - `state.py`: `ConductRAGResearch`만 추가
  - `configuration.py`: `RAGConfig` import 및 통합만 추가
  - `deep_researcher.py`: Supervisor 통합 (선택사항)

### 다음 단계

1. 벡터 데이터베이스 선택 및 설정
2. 문서 인덱싱 (벡터 데이터베이스에 문서 저장)
3. `rag.py` 모듈 확인 및 테스트
4. Supervisor 통합 (필요한 경우)
5. 테스트 및 검증
6. 프로덕션 배포
