"""RAG (Retrieval-Augmented Generation) Agent implementation for Deep Research.

This module provides RAG agent functionality that conducts research using vector databases
to retrieve relevant documents from internal knowledge bases.

All RAG-related code is primarily contained in this module, including:
- RAGConfig: Configuration model for RAG settings
- RAGAgentState: State definition for RAG agent
- RAGAgentOutputState: Output state from RAG agent
- ConductRAGResearch: Structured output for supervisor to delegate RAG research
- Vector store utilities and RAG search tool
- RAG agent nodes and subgraph
"""

import asyncio
import operator
from typing import Annotated, Literal, Optional

from langchain.chat_models import init_chat_model
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import (
    Chroma,
    FAISS,
    Pinecone,
    Qdrant,
    Weaviate,
)
from langchain_core.embeddings import Embeddings
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    MessageLikeRepresentation,
    SystemMessage,
    ToolMessage,
    filter_messages,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolArg, tool
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from open_deep_research.configuration import Configuration
from open_deep_research.prompts import (
    compress_research_simple_human_message,
    compress_research_system_prompt,
)
from open_deep_research.state import (
    ResearchComplete,
    override_reducer,
)
from open_deep_research.utils import (
    execute_tool_safely,
    get_api_key_for_model,
    get_today_str,
    is_token_limit_exceeded,
    remove_up_to_last_ai_message,
    think_tool,
)

# Initialize a configurable model that we will use throughout the agent
# This should match the one in deep_researcher.py
try:
    from open_deep_research.deep_researcher import configurable_model
except ImportError:
    # Fallback if deep_researcher is not imported
    configurable_model = init_chat_model(
        configurable_fields=("model", "max_tokens", "api_key"),
    )


##########################
# RAG Configuration Model
##########################

class RAGConfig(BaseModel):
    """RAG agent configuration for vector database integration."""
    
    vector_store_type: Literal["chroma", "pinecone", "weaviate", "qdrant", "faiss", "pgvector"] = Field(
        default="chroma",
        metadata={
            "x_oap_ui_config": {
                "type": "select",
                "default": "chroma",
                "description": "Vector database type for RAG agent",
                "options": [
                    {"label": "Chroma", "value": "chroma"},
                    {"label": "Pinecone", "value": "pinecone"},
                    {"label": "Weaviate", "value": "weaviate"},
                    {"label": "Qdrant", "value": "qdrant"},
                    {"label": "FAISS", "value": "faiss"},
                    {"label": "PostgreSQL (pgvector)", "value": "pgvector"}
                ]
            }
        }
    )
    
    vector_store_path: Optional[str] = Field(
        default=None,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "description": "Path or connection string for vector database. For Chroma/FAISS: local path. For Pinecone/Weaviate/Qdrant: connection URL. For pgvector: PostgreSQL connection string."
            }
        }
    )
    
    collection_name: Optional[str] = Field(
        default="documents",
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "description": "Collection or index name in vector database"
            }
        }
    )
    
    embedding_model: str = Field(
        default="openai:text-embedding-3-small",
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": "openai:text-embedding-3-small",
                "description": "Embedding model for vector search. Format: 'provider:model-name' (e.g., 'openai:text-embedding-3-small', 'openai:text-embedding-3-large')"
            }
        }
    )
    
    top_k: int = Field(
        default=5,
        metadata={
            "x_oap_ui_config": {
                "type": "slider",
                "default": 5,
                "min": 1,
                "max": 20,
                "step": 1,
                "description": "Number of documents to retrieve from vector database per search"
            }
        }
    )
    
    similarity_threshold: Optional[float] = Field(
        default=None,
        metadata={
            "x_oap_ui_config": {
                "type": "number",
                "default": None,
                "min": 0.0,
                "max": 1.0,
                "step": 0.01,
                "description": "Minimum similarity score threshold (0.0-1.0). Documents below this threshold will be filtered out. Leave empty to retrieve all top_k results."
            }
        }
    )


##########################
# RAG State Definitions
##########################

class RAGAgentState(TypedDict):
    """State for RAG agent conducting research from vector database."""
    
    rag_agent_messages: Annotated[list[MessageLikeRepresentation], operator.add]
    tool_call_iterations: int
    research_topic: str
    retrieval_query: Optional[str]
    compressed_research: str
    raw_notes: Annotated[list[str], override_reducer]


class RAGAgentOutputState(BaseModel):
    """Output state from RAG agent."""
    
    compressed_research: str
    raw_notes: Annotated[list[str], override_reducer] = []


##########################
# RAG System Prompt
##########################

rag_system_prompt = """You are a specialized RAG (Retrieval-Augmented Generation) research agent. Your role is to conduct research using an internal knowledge base stored in a vector database.

Today's date is {date}.

**Your Capabilities:**
- Search the internal knowledge base using vector similarity search (rag_search tool)
- Retrieve up to {top_k} relevant documents per search
- Analyze and synthesize information from retrieved documents
- Use think_tool for strategic planning between searches
- Signal completion with ResearchComplete when satisfied with findings

**Vector Database Type:** {vector_store_type}

**Research Guidelines:**
1. **Query Formulation**: When using rag_search, formulate clear, specific queries that match the language and terminology used in the knowledge base
2. **Iterative Search**: If initial results are insufficient, try rephrasing your query or using different keywords
3. **Document Analysis**: Carefully read retrieved documents and extract relevant information
4. **Synthesis**: Combine information from multiple documents to provide comprehensive answers
5. **Limitations**: If the knowledge base doesn't contain relevant information, acknowledge this and suggest using web search instead

**When to Use RAG vs Web Search:**
- Use RAG for: Internal documents, proprietary information, historical data, organizational knowledge
- Use Web Search (via ConductResearch) for: Current events, public information, external sources

**Important:**
- You have a maximum of {max_react_tool_calls} tool call iterations
- Use think_tool to plan your approach before searching
- Call ResearchComplete when you have gathered sufficient information
- If no relevant documents are found after multiple searches, acknowledge this limitation

Begin by understanding the research topic, then search the knowledge base to find relevant information."""


##########################
# Vector Store Utilities
##########################

def get_embedding_model(rag_config: RAGConfig, config: RunnableConfig) -> Embeddings:
    """Initialize embedding model based on configuration.
    
    Args:
        rag_config: RAG configuration containing embedding model settings
        config: Runtime configuration for API key access
        
    Returns:
        Initialized embedding model instance
    """
    embedding_model_str = rag_config.embedding_model
    
    # Parse provider and model name (format: "provider:model-name")
    if ":" in embedding_model_str:
        provider, model_name = embedding_model_str.split(":", 1)
    else:
        # Default to OpenAI if no provider specified
        provider = "openai"
        model_name = embedding_model_str
    
    # Get API key for the model
    api_key = None
    try:
        from open_deep_research.utils import get_api_key_for_model
        api_key = get_api_key_for_model(embedding_model_str, config)
    except Exception:
        pass
    
    if provider == "openai":
        if not api_key:
            raise ValueError(
                f"API key required for OpenAI embedding model: {model_name}. "
                "Please set OPENAI_API_KEY environment variable or configure it in the config."
            )
        return OpenAIEmbeddings(
            model=model_name,
            openai_api_key=api_key
        )
    elif provider == "huggingface":
        # HuggingFace embedding model (local execution)
        return HuggingFaceEmbeddings(model_name=model_name)
    else:
        raise ValueError(
            f"Unsupported embedding provider: {provider}. "
            "Supported providers: 'openai', 'huggingface'"
        )


def get_vector_store(rag_config: RAGConfig, config: RunnableConfig):
    """Initialize and return vector store based on configuration.
    
    Args:
        rag_config: RAG configuration containing vector store settings
        config: Runtime configuration for API keys and connection strings
        
    Returns:
        Initialized vector store instance
        
    Raises:
        ValueError: If vector store type is unsupported or configuration is invalid
    """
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
            raise ValueError(
                "Pinecone requires connection information in vector_store_path. "
                "Please provide Pinecone API key or connection URL."
            )
        # Pinecone 연결 설정
        # vector_store_path에 API key가 포함되어 있을 수 있음
        try:
            import pinecone
            from pinecone import Pinecone as PineconeClient
            
            # API key 추출 (형식: "api-key" 또는 "https://api-key")
            api_key = vector_store_path.replace("https://", "").replace("http://", "")
            
            # Pinecone 인덱스 연결
            pc = PineconeClient(api_key=api_key)
            index = pc.Index(collection_name)
            
            return Pinecone(
                index=index,
                embedding=embedding_model,
                text_key="text"
            )
        except ImportError:
            raise ValueError(
                "Pinecone client not installed. Install with: pip install pinecone-client"
            )
        except Exception as e:
            raise ValueError(f"Failed to connect to Pinecone: {str(e)}")
    
    elif vector_store_type == "weaviate":
        if not vector_store_path:
            raise ValueError(
                "Weaviate requires connection URL in vector_store_path. "
                "Please provide Weaviate server URL (e.g., 'http://localhost:8080')."
            )
        try:
            return Weaviate.from_existing_index(
                weaviate_url=vector_store_path,
                index_name=collection_name,
                embedding=embedding_model
            )
        except ImportError:
            raise ValueError(
                "Weaviate client not installed. Install with: pip install weaviate-client"
            )
        except Exception as e:
            raise ValueError(f"Failed to connect to Weaviate: {str(e)}")
    
    elif vector_store_type == "qdrant":
        if not vector_store_path:
            raise ValueError(
                "Qdrant requires connection URL in vector_store_path. "
                "Please provide Qdrant server URL (e.g., 'http://localhost:6333')."
            )
        try:
            from qdrant_client import QdrantClient
            
            # URL에서 호스트와 포트 추출
            url_parts = vector_store_path.replace("http://", "").replace("https://", "").split(":")
            host = url_parts[0]
            port = int(url_parts[1]) if len(url_parts) > 1 else 6333
            
            client = QdrantClient(host=host, port=port)
            
            return Qdrant(
                client=client,
                collection_name=collection_name,
                embeddings=embedding_model
            )
        except ImportError:
            raise ValueError(
                "Qdrant client not installed. Install with: pip install qdrant-client"
            )
        except Exception as e:
            raise ValueError(f"Failed to connect to Qdrant: {str(e)}")
    
    elif vector_store_type == "faiss":
        if not vector_store_path:
            raise ValueError(
                "FAISS requires local path in vector_store_path. "
                "Please provide path to FAISS index directory."
            )
        try:
            return FAISS.load_local(
                folder_path=vector_store_path,
                embeddings=embedding_model,
                allow_dangerous_deserialization=True
            )
        except ImportError:
            raise ValueError(
                "FAISS not installed. Install with: pip install faiss-cpu (or faiss-gpu for GPU support)"
            )
        except Exception as e:
            raise ValueError(f"Failed to load FAISS index: {str(e)}")
    
    elif vector_store_type == "pgvector":
        if not vector_store_path:
            raise ValueError(
                "pgvector requires PostgreSQL connection string in vector_store_path. "
                "Please provide PostgreSQL connection string (e.g., 'postgresql://user:password@localhost/dbname')."
            )
        try:
            return PGVector.from_existing_index(
                embedding=embedding_model,
                connection=vector_store_path,
                table_name=collection_name
            )
        except ImportError:
            raise ValueError(
                "PostgreSQL vector store not installed. Install with: pip install langchain-postgres psycopg2-binary"
            )
        except Exception as e:
            raise ValueError(f"Failed to connect to PostgreSQL: {str(e)}")
    
    else:
        raise ValueError(
            f"Unsupported vector store type: {vector_store_type}. "
            "Supported types: 'chroma', 'pinecone', 'weaviate', 'qdrant', 'faiss', 'pgvector'"
        )


##########################
# RAG Search Tool
##########################

RAG_SEARCH_DESCRIPTION = (
    "Search internal knowledge base using vector similarity. "
    "Use this tool to retrieve relevant documents from the vector database based on semantic similarity to your query. "
    "The tool will return the most relevant documents along with their similarity scores."
)

@tool(description=RAG_SEARCH_DESCRIPTION)
async def rag_search(
    query: str,
    top_k: Annotated[int, InjectedToolArg] = 5,
    config: RunnableConfig = None
) -> str:
    """Search internal knowledge base using vector similarity.
    
    Args:
        query: Search query for vector similarity search
        top_k: Number of documents to retrieve (default from config, can be overridden)
        config: Runtime configuration for RAG settings
        
    Returns:
        Formatted string containing retrieved documents with metadata and similarity scores
    """
    try:
        configurable = Configuration.from_runnable_config(config)
        
        if not configurable.rag_config:
            return (
                "Error: RAG configuration not found. "
                "Please configure RAG settings in the configuration to use RAG search. "
                "You may want to use web search (ConductResearch) instead."
            )
        
        # 벡터 스토어 및 임베딩 모델 초기화
        vector_store = get_vector_store(configurable.rag_config, config)
        
        # 유사도 검색 수행
        # top_k는 설정값을 기본으로 사용하되, 도구 호출 시 다른 값이 제공되면 사용
        search_k = configurable.rag_config.top_k if top_k == 5 else top_k
        
        # similarity_search_with_score로 검색하여 유사도 점수도 함께 반환
        results = vector_store.similarity_search_with_score(
            query,
            k=search_k
        )
        
        # 유사도 임계값 필터링 (설정된 경우)
        if configurable.rag_config.similarity_threshold is not None:
            results = [
                (doc, score) for doc, score in results
                if score >= configurable.rag_config.similarity_threshold
            ]
        
        if not results:
            return (
                f"No relevant documents found in knowledge base for query: '{query}'. "
                "Try rephrasing your query with different keywords, or consider using web search (ConductResearch) instead."
            )
        
        # 결과 포맷팅
        formatted_output = f"RAG Search results from knowledge base (query: '{query}'):\n\n"
        
        for i, (doc, score) in enumerate(results, 1):
            formatted_output += f"\n--- DOCUMENT {i} (Similarity Score: {score:.3f}) ---\n"
            
            # 메타데이터 포함
            if doc.metadata:
                if "source" in doc.metadata:
                    formatted_output += f"Source: {doc.metadata['source']}\n"
                if "title" in doc.metadata:
                    formatted_output += f"Title: {doc.metadata['title']}\n"
                if "date" in doc.metadata:
                    formatted_output += f"Date: {doc.metadata['date']}\n"
                if "type" in doc.metadata:
                    formatted_output += f"Type: {doc.metadata['type']}\n"
            
            formatted_output += f"\nContent:\n{doc.page_content}\n"
            formatted_output += "\n" + "-" * 80 + "\n"
        
        return formatted_output
        
    except ValueError as e:
        # Configuration errors
        return f"Error: {str(e)}. Please check your RAG configuration."
    except Exception as e:
        # Other errors (connection failures, etc.)
        return (
            f"Error performing RAG search: {str(e)}. "
            "Please try web search (ConductResearch) instead or check your RAG configuration and vector database connection."
        )


##########################
# RAG Agent Nodes
##########################


async def rag_agent(state: RAGAgentState, config: RunnableConfig) -> Command[Literal["rag_agent_tools"]]:
    """RAG agent that conducts research using vector database.
    
    This agent is given a specific research topic by the supervisor and uses
    vector similarity search to retrieve relevant documents from the knowledge base.
    It can use think_tool for strategic planning between searches.
    
    Args:
        state: Current RAG agent state with messages and topic context
        config: Runtime configuration with model settings and RAG configuration
        
    Returns:
        Command to proceed to rag_agent_tools for tool execution
        
    Raises:
        ValueError: If RAG configuration is not found
    """
    # Step 1: Load configuration and validate RAG availability
    configurable = Configuration.from_runnable_config(config)
    rag_agent_messages = state.get("rag_agent_messages", [])
    
    if not configurable.rag_config:
        raise ValueError(
            "RAG configuration not found. Please configure RAG settings to use RAG agent. "
            "You may want to use web search (ConductResearch) instead."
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
    # Note: rag_system_prompt is defined in this module
    rag_prompt = rag_system_prompt.format(
        date=get_today_str(),
        top_k=configurable.rag_config.top_k,
        vector_store_type=configurable.rag_config.vector_store_type,
        max_react_tool_calls=configurable.max_react_tool_calls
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


async def compress_rag_research(state: RAGAgentState, config: RunnableConfig):
    """Compress and synthesize RAG research findings into a concise summary.
    
    This function takes all the RAG research findings, tool outputs, and AI messages
    and distills them into a clean, comprehensive summary while preserving all
    important information and findings.
    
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
    
    # Add instruction to switch from research mode to compression mode
    rag_agent_messages.append(HumanMessage(content=compress_research_simple_human_message))
    
    # Step 3: Attempt compression with retry logic for token limit issues
    synthesis_attempts = 0
    max_attempts = 3
    
    while synthesis_attempts < max_attempts:
        try:
            # Create system prompt focused on compression task
            compression_prompt = compress_research_system_prompt.format(date=get_today_str())
            messages = [SystemMessage(content=compression_prompt)] + rag_agent_messages
            
            # Execute compression
            response = await synthesizer_model.ainvoke(messages)
            
            # Extract raw notes from all tool and AI messages
            raw_notes_content = "\n".join([
                str(message.content)
                for message in filter_messages(rag_agent_messages, include_types=["tool", "ai"])
            ])
            
            # Return successful compression result
            return {
                "compressed_research": str(response.content),
                "raw_notes": [raw_notes_content]
            }
            
        except Exception as e:
            synthesis_attempts += 1
            
            # Handle token limit exceeded by removing older messages
            if is_token_limit_exceeded(e, configurable.research_model):
                rag_agent_messages = remove_up_to_last_ai_message(rag_agent_messages)
                continue
            
            # For other errors, continue retrying
            continue
    
    # Step 4: Return error result if all attempts failed
    raw_notes_content = "\n".join([
        str(message.content)
        for message in filter_messages(rag_agent_messages, include_types=["tool", "ai"])
    ])
    
    return {
        "compressed_research": "Error synthesizing RAG research report: Maximum retries exceeded",
        "raw_notes": [raw_notes_content]
    }


##########################
# RAG Agent Subgraph Construction
##########################

# RAG Agent 서브그래프 빌드
# 이 함수는 deep_researcher.py에서 호출되어 사용됩니다
def build_rag_agent_subgraph():
    """Build and compile the RAG agent subgraph.
    
    Returns:
        Compiled RAG agent subgraph ready for use in supervisor
    """
    # RAGAgentState and RAGAgentOutputState are defined in this module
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
    
    return rag_agent_builder.compile()


# 컴파일된 서브그래프 (lazy initialization)
_rag_agent_subgraph = None

def get_rag_agent_subgraph():
    """Get or create the RAG agent subgraph instance.
    
    Returns:
        Compiled RAG agent subgraph
    """
    global _rag_agent_subgraph
    if _rag_agent_subgraph is None:
        _rag_agent_subgraph = build_rag_agent_subgraph()
    return _rag_agent_subgraph


##########################
# Exports for use in other modules
##########################

# Export RAGConfig for use in configuration.py
__all__ = [
    "RAGConfig",
    "RAGAgentState",
    "RAGAgentOutputState",
    "rag_system_prompt",
    "get_embedding_model",
    "get_vector_store",
    "rag_search",
    "rag_agent",
    "rag_agent_tools",
    "compress_rag_research",
    "build_rag_agent_subgraph",
    "get_rag_agent_subgraph",
]
