import json
import os
import re
from datetime import datetime
from difflib import get_close_matches
from typing import Optional
from pymilvus import (
    connections,
    Collection,
    FieldSchema,
    CollectionSchema,
    DataType,
    utility,
    AnnSearchRequest,
    RRFRanker,
)
import numpy as np
from openai import OpenAI
from FlagEmbedding import BGEM3FlagModel

# Initialize BGE-M3 model for hybrid (dense + sparse) file name embeddings
print("Loading BGE-M3 model...")
FILE_NAME_ENCODER = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
print("✅ BGE-M3 model loaded")

# --- Configuration ---
MILVUS_HOST = "localhost"
MILVUS_PORT = "19560"
# Use a unique test collection name to avoid conflicts with production data
COLLECTION_NAME = "test_production_schema_demo"
EMBEDDING_DIM = 1024  # Production embedding dimension
FILE_NAME_EMBEDDING_DIM = 1024  # BGE-M3 dense embedding dimension

# Set to True to prevent accidental deletion of existing collections
# Can be overridden via SAFE_MODE environment variable (e.g., SAFE_MODE=false)
SAFE_MODE = os.environ.get("SAFE_MODE", "true").lower() != "false"

# --- LLM Configuration ---
LLM_BASE_URL = "http://10.10.10.22:9991/v1"
LLM_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"
LLM_API_KEY = "not-needed"  # Local server typically doesn't need API key

# Set to True to use LLM for filter extraction, False for mock keyword-based
USE_LLM_EXTRACTION = True

# --- Valid Values for Filters (used for normalization) ---
# Multi-tenancy identifiers
VALID_TENANT_IDS = ["tenant-001", "tenant-002", "tenant-003"]
VALID_ACCOUNT_IDS = ["acc-alpha", "acc-beta", "acc-gamma"]
VALID_HUB_IDS = ["hub-docs", "hub-meetings", "hub-reports"]

# File types
VALID_FILE_TYPES = ["pdf", "docx", "mp4", "mp3", "txt", "pptx"]

# Source types
VALID_SOURCES = ["local", "sharepoint"]

# Common typos/variations mapping (manual overrides)
TYPO_CORRECTIONS = {
    # File types
    "word": "docx",
    "doc": "docx",
    "video": "mp4",
    "audio": "mp3",
    "powerpoint": "pptx",
    "ppt": "pptx",
    "text": "txt",
    # Common file type typos
    "docs": "docx",
    "vidoe": "mp4",
    "documnet": "docx",
    # Source aliases
    "cloud": "sharepoint",
    "teams": "sharepoint",
    "sp": "sharepoint",
    "onedrive": "sharepoint",
    "desktop": "local",
    "laptop": "local",
    "my computer": "local",
    "locally": "local",
}

# --- Mock Data (Production Schema) ---
# Simulates documents with multi-tenancy, hub organization, and file metadata
import uuid


def generate_uuid():
    """Generate a UUID string."""
    return str(uuid.uuid4())


# Mock documents focused on file_name TEXT_MATCH testing with typo-prone names
# TEXT_MATCH tokenizes on: underscores (_), dots (.), spaces, hyphens (-)
MOCK_DOCUMENTS = [
    # === CLIENT DOCUMENTS - BASF (German chemical company) ===
    {
        "id": "doc-001",
        "tenant_id": "tenant-001",
        "account_id": "acc-alpha",
        "hub_id": "hub-docs",
        "hub_item_id": "item-001",
        "source": "local",
        "file_type": "pdf",
        "file_name": "basf_requirements_specification_v2.pdf",
        "layer": 1,
        "created_at": "2026-01-18",
        "metadata": {"client": "BASF"},
        "text": "BASF chemical tracking requirements specification document.",
    },
    {
        "id": "doc-002",
        "tenant_id": "tenant-001",
        "account_id": "acc-alpha",
        "hub_id": "hub-docs",
        "hub_item_id": "item-002",
        "source": "sharepoint",
        "file_type": "mp4",
        "file_name": "basf_kickoff_meeting_recording.mp4",
        "layer": 1,
        "created_at": "2026-01-17",
        "metadata": {"client": "BASF"},
        "text": "BASF project kickoff meeting recording with stakeholders.",
    },
    {
        "id": "doc-003",
        "tenant_id": "tenant-001",
        "account_id": "acc-alpha",
        "hub_id": "hub-docs",
        "hub_item_id": "item-003",
        "source": "sharepoint",
        "file_type": "docx",
        "file_name": "basf_partnership_agreement_draft.docx",
        "layer": 1,
        "created_at": "2026-01-16",
        "metadata": {"client": "BASF"},
        "text": "BASF partnership contract draft for review and signature.",
    },
    # === BASF DOCUMENTS FROM YESTERDAY (for date filter testing) ===
    {
        "id": "doc-basf-y1",
        "tenant_id": "tenant-001",
        "account_id": "acc-alpha",
        "hub_id": "hub-docs",
        "hub_item_id": "item-basf-y1",
        "source": "local",
        "file_type": "pdf",
        "file_name": "basf_quarterly_report_q4_2025.pdf",
        "layer": 1,
        "created_at": "2026-01-19",
        "metadata": {"client": "BASF"},
        "text": "BASF quarterly financial report for Q4 2025 with revenue analysis.",
    },
    {
        "id": "doc-basf-y2",
        "tenant_id": "tenant-001",
        "account_id": "acc-alpha",
        "hub_id": "hub-docs",
        "hub_item_id": "item-basf-y2",
        "source": "sharepoint",
        "file_type": "mp4",
        "file_name": "basf_team_standup_meeting.mp4",
        "layer": 1,
        "created_at": "2026-01-19",
        "metadata": {"client": "BASF"},
        "text": "BASF daily team standup meeting recording from yesterday.",
    },
    {
        "id": "doc-basf-y3",
        "tenant_id": "tenant-001",
        "account_id": "acc-alpha",
        "hub_id": "hub-docs",
        "hub_item_id": "item-basf-y3",
        "source": "local",
        "file_type": "docx",
        "file_name": "basf_action_items_summary.docx",
        "layer": 1,
        "created_at": "2026-01-19",
        "metadata": {"client": "BASF"},
        "text": "BASF meeting action items and next steps summary document.",
    },
    # === CLIENT DOCUMENTS - Siemens ===
    {
        "id": "doc-004",
        "tenant_id": "tenant-001",
        "account_id": "acc-alpha",
        "hub_id": "hub-docs",
        "hub_item_id": "item-004",
        "source": "local",
        "file_type": "pdf",
        "file_name": "siemens_industrial_automation_proposal.pdf",
        "layer": 1,
        "created_at": "2026-01-15",
        "metadata": {"client": "Siemens"},
        "text": "Industrial automation proposal for Siemens manufacturing division.",
    },
    {
        "id": "doc-005",
        "tenant_id": "tenant-001",
        "account_id": "acc-alpha",
        "hub_id": "hub-docs",
        "hub_item_id": "item-005",
        "source": "sharepoint",
        "file_type": "pptx",
        "file_name": "siemens_quarterly_business_review.pptx",
        "layer": 1,
        "created_at": "2026-01-14",
        "metadata": {"client": "Siemens"},
        "text": "Quarterly business review presentation for Siemens account.",
    },
    # === CLIENT DOCUMENTS - Volkswagen ===
    {
        "id": "doc-006",
        "tenant_id": "tenant-002",
        "account_id": "acc-beta",
        "hub_id": "hub-docs",
        "hub_item_id": "item-006",
        "source": "local",
        "file_type": "pdf",
        "file_name": "volkswagen_ev_integration_roadmap.pdf",
        "layer": 1,
        "created_at": "2026-01-13",
        "metadata": {"client": "Volkswagen"},
        "text": "Electric vehicle integration roadmap for Volkswagen partnership.",
    },
    {
        "id": "doc-007",
        "tenant_id": "tenant-002",
        "account_id": "acc-beta",
        "hub_id": "hub-docs",
        "hub_item_id": "item-007",
        "source": "sharepoint",
        "file_type": "mp4",
        "file_name": "volkswagen_factory_tour_recording.mp4",
        "layer": 1,
        "created_at": "2026-01-12",
        "metadata": {"client": "Volkswagen"},
        "text": "Virtual factory tour recording from Volkswagen facility visit.",
    },
    # === TECHNOLOGY TRAINING ===
    {
        "id": "doc-008",
        "tenant_id": "tenant-002",
        "account_id": "acc-beta",
        "hub_id": "hub-docs",
        "hub_item_id": "item-008",
        "source": "local",
        "file_type": "mp4",
        "file_name": "kubernetes_deployment_tutorial.mp4",
        "layer": 1,
        "created_at": "2026-01-11",
        "metadata": {"topic": "kubernetes"},
        "text": "Tutorial on Kubernetes deployment strategies and best practices.",
    },
    {
        "id": "doc-009",
        "tenant_id": "tenant-002",
        "account_id": "acc-beta",
        "hub_id": "hub-docs",
        "hub_item_id": "item-009",
        "source": "sharepoint",
        "file_type": "pdf",
        "file_name": "kubernetes_troubleshooting_guide.pdf",
        "layer": 1,
        "created_at": "2026-01-10",
        "metadata": {"topic": "kubernetes"},
        "text": "Troubleshooting guide for common Kubernetes issues.",
    },
    # === FINANCIAL & COMPLIANCE ===
    {
        "id": "doc-010",
        "tenant_id": "tenant-003",
        "account_id": "acc-gamma",
        "hub_id": "hub-reports",
        "hub_item_id": "item-010",
        "source": "sharepoint",
        "file_type": "pdf",
        "file_name": "quarterly_financial_statements_q4.pdf",
        "layer": 1,
        "created_at": "2025-12-31",
        "metadata": {"report_type": "financial"},
        "text": "Q4 2025 quarterly financial statements and audit report.",
    },
    {
        "id": "doc-011",
        "tenant_id": "tenant-003",
        "account_id": "acc-gamma",
        "hub_id": "hub-reports",
        "hub_item_id": "item-011",
        "source": "local",
        "file_type": "pdf",
        "file_name": "compliance_assessment_report_2025.pdf",
        "layer": 1,
        "created_at": "2025-12-20",
        "metadata": {"report_type": "compliance"},
        "text": "Annual compliance assessment report for regulatory requirements.",
    },
    # === HR & EMPLOYEE DOCUMENTS ===
    {
        "id": "doc-012",
        "tenant_id": "tenant-003",
        "account_id": "acc-gamma",
        "hub_id": "hub-docs",
        "hub_item_id": "item-012",
        "source": "sharepoint",
        "file_type": "docx",
        "file_name": "employee_handbook_2026_edition.docx",
        "layer": 1,
        "created_at": "2026-01-05",
        "metadata": {"department": "hr"},
        "text": "Updated employee handbook with new policies for 2026.",
    },
    {
        "id": "doc-013",
        "tenant_id": "tenant-003",
        "account_id": "acc-gamma",
        "hub_id": "hub-docs",
        "hub_item_id": "item-013",
        "source": "local",
        "file_type": "pdf",
        "file_name": "performance_evaluation_guidelines.pdf",
        "layer": 1,
        "created_at": "2026-01-06",
        "metadata": {"department": "hr"},
        "text": "Guidelines for conducting performance evaluations.",
    },
    # === SALES & MARKETING ===
    {
        "id": "doc-014",
        "tenant_id": "tenant-001",
        "account_id": "acc-alpha",
        "hub_id": "hub-docs",
        "hub_item_id": "item-014",
        "source": "local",
        "file_type": "pptx",
        "file_name": "enterprise_sales_presentation_2026.pptx",
        "layer": 1,
        "created_at": "2026-01-08",
        "metadata": {"department": "sales"},
        "text": "Enterprise sales presentation deck for 2026 strategy.",
    },
    {
        "id": "doc-015",
        "tenant_id": "tenant-001",
        "account_id": "acc-alpha",
        "hub_id": "hub-docs",
        "hub_item_id": "item-015",
        "source": "sharepoint",
        "file_type": "pdf",
        "file_name": "marketing_campaign_analysis_january.pdf",
        "layer": 1,
        "created_at": "2026-01-18",
        "metadata": {"department": "marketing"},
        "text": "January marketing campaign performance analysis and insights.",
    },
    # === MEETING RECORDINGS ===
    {
        "id": "doc-016",
        "tenant_id": "tenant-002",
        "account_id": "acc-beta",
        "hub_id": "hub-meetings",
        "hub_item_id": "item-016",
        "source": "sharepoint",
        "file_type": "mp4",
        "file_name": "architecture_review_board_meeting.mp4",
        "layer": 1,
        "created_at": "2026-01-09",
        "metadata": {"meeting_type": "review"},
        "text": "Architecture review board meeting discussing system design.",
    },
]

# --- LLM Prompt Template (Production Schema) ---
LLM_FILTER_EXTRACTION_PROMPT = """You are a filter extraction assistant. Given a natural language query about documents, extract relevant metadata filters for a document management system.

TODAY'S DATE: {current_date}

Use this date to interpret relative time references:
- "last month" → the previous calendar month
- "this month" → the current calendar month
- "last week" → 7 days before today
- "yesterday" → the day before today
- "January" (no year specified) → January of the current year ({current_year})
- Always use format YYYY-MM-DD for dates

IMPORTANT: Users may have typos or use abbreviations. You MUST normalize all values to the exact valid values listed below.

Available filter fields and their EXACT valid values:

FILE FILTERS:
- file_type: Document type. Valid: "pdf", "docx", "mp4", "mp3", "txt", "pptx"
  * "word", "doc" → use "docx"
  * "video" → use "mp4"
  * "audio" → use "mp3"
  * "powerpoint", "ppt" → use "pptx"
- file_name: Keywords from the file name the user is looking for
  * Extract ONLY the key identifier words (not common words like "video", "file", "uploaded")
  * Example: "basf document" → file_name: "basf"
  * Example: "acme contract" → file_name: "acme"
  * Example: "kubernetes training" → file_name: "kubernetes"
- source: Where the document is stored. Valid: "local", "sharepoint"
  * "my computer", "desktop", "laptop", "locally" → use "local"
  * "sharepoint", "sp", "cloud", "teams" → use "sharepoint"

DATE FILTERS:
- date_from: Start date for date range filter (format: YYYY-MM-DD)
- date_to: End date for date range filter (format: YYYY-MM-DD)

Instructions:
1. Analyze the query to identify any mentioned or implied filters
2. CORRECT any typos or abbreviations to the EXACT valid values above
3. For date mentions, use TODAY'S DATE above to calculate the correct date range
4. Only include filters that are clearly indicated in the query
5. For file_name, extract the key identifying word(s) that would match a file name
6. Return a JSON object with only the relevant filters

Examples (assuming today is {current_date}):
Query: "Show me documents from last month"
Output: {{"date_from": "{last_month_start}", "date_to": "{last_month_end}"}}

Query: "Find all PDF files"
Output: {{"file_type": "pdf"}}

Query: "Show me video recordings"
Output: {{"file_type": "mp4"}}

Query: "give me details about basf document uploaded yesterday"
Output: {{"file_name": "basf", "date_from": "{yesterday}", "date_to": "{yesterday}"}}

Query: "show me the acme contract"
Output: {{"file_name": "acme"}}

Query: "find videos from sharepoint"
Output: {{"source": "sharepoint", "file_type": "mp4"}}

Query: "local documents added this month"
Output: {{"source": "local", "date_from": "{this_month_start}", "date_to": "{this_month_end}"}}

Now extract filters from this query:
Query: "{query}"
Output: """


def get_mock_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Generate a mock embedding (replace with real embedding model)."""
    np.random.seed(hash(text) % 2**32)
    return np.random.rand(dim).tolist()


def get_file_name_embedding(file_name: str) -> dict:
    """
    Generate dense and sparse embeddings for file name using BGE-M3.

    Returns dict with 'dense' and 'sparse' embeddings for hybrid search.
    """
    # Extract tokens from file name (split on _, -, .)
    tokens = re.split(r"[_\-\.\s]+", file_name.lower())
    # Remove extension and common words
    tokens = [
        t
        for t in tokens
        if t
        and t not in ["pdf", "docx", "mp4", "mp3", "pptx", "txt", "v2", "2025", "2026"]
    ]

    # Join tokens into a readable string for the model
    text = " ".join(tokens)

    # Generate embeddings using BGE-M3 (returns dense and sparse)
    output = FILE_NAME_ENCODER.encode(
        [text],
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )

    return {
        "dense": output["dense_vecs"][0].tolist(),
        "sparse": output["lexical_weights"][0],  # Dict of {token_id: weight}
    }


def sparse_to_dict(sparse_weights: dict) -> dict:
    """Convert sparse weights to Milvus-compatible format."""
    # sparse_weights is {token_id: weight}
    return {int(k): float(v) for k, v in sparse_weights.items()}


def search_similar_file_name(
    collection: Collection,
    query_file_name: str,
    top_k: int = 3,
    threshold: float = 0.01,
) -> Optional[str]:
    """
    Search for similar file names using hybrid (dense + sparse) vector search.

    Uses BGE-M3's dense embeddings for semantic similarity and
    sparse embeddings for lexical/token-level matching (good for typos).

    Args:
        collection: Milvus collection to search
        query_file_name: The file name query (may contain typos)
        top_k: Number of top results to consider
        threshold: Minimum similarity threshold to accept a match

    Returns:
        The best matching file name token, or None if no good match found
    """
    # Generate hybrid embeddings for the query file name
    embeddings = get_file_name_embedding(query_file_name)
    query_dense = embeddings["dense"]
    query_sparse = sparse_to_dict(embeddings["sparse"])

    # Create search requests for hybrid search
    dense_search_params = {"metric_type": "COSINE", "params": {"nprobe": 10}}
    sparse_search_params = {"metric_type": "IP", "params": {"drop_ratio_search": 0.2}}

    # Dense search request
    dense_req = AnnSearchRequest(
        data=[query_dense],
        anns_field="file_name_vector",
        param=dense_search_params,
        limit=top_k,
    )

    # Sparse search request
    sparse_req = AnnSearchRequest(
        data=[query_sparse],
        anns_field="file_name_sparse",
        param=sparse_search_params,
        limit=top_k,
    )

    # Hybrid search with RRF (Reciprocal Rank Fusion)
    results = collection.hybrid_search(
        reqs=[dense_req, sparse_req],
        rerank=RRFRanker(k=60),
        limit=top_k,
        output_fields=["file_name"],
    )

    if not results or len(results) == 0 or len(results[0]) == 0:
        return None

    # Get the best match (hybrid_search returns list of HybridHits, each contains Hit objects)
    best_match = results[0][0]  # First result set, first hit
    best_score = best_match.distance  # RRF score
    best_file_name = best_match.entity.get("file_name", "")

    print(
        f"  🔎 Hybrid search: '{query_file_name}' → '{best_file_name}' (RRF score: {best_score:.4f})"
    )

    # Check if score meets threshold
    if best_score < threshold:
        print(
            f"  ⚠️  Score {best_score:.4f} below threshold {threshold}, keeping original"
        )
        return None

    # Extract the key token from the matched file name that's most similar to the query
    tokens = re.split(r"[_\-\.\s]+", best_file_name.lower())
    tokens = [
        t
        for t in tokens
        if t
        and t not in ["pdf", "docx", "mp4", "mp3", "pptx", "txt", "v2", "2025", "2026"]
    ]

    # Find the token most similar to the query
    query_lower = query_file_name.lower().strip()

    # Use difflib to find the best matching token
    from difflib import SequenceMatcher

    best_token = None
    best_ratio = 0

    for token in tokens:
        ratio = SequenceMatcher(None, query_lower, token).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_token = token

    if best_token and best_ratio > 0.4:
        print(
            f"  ✅ Corrected file name: '{query_file_name}' → '{best_token}' (similarity: {best_ratio:.2f})"
        )
        return best_token

    # Fallback: return the first significant token from the file name
    if tokens:
        print(f"  ✅ Using first token: '{tokens[0]}'")
        return tokens[0]

    return None


def normalize_filter_value(
    value: str, valid_values: list[str], field_name: str
) -> Optional[str]:
    """
    Normalize a filter value to match valid values using fuzzy matching.

    Args:
        value: The raw value from LLM extraction (may have typos)
        valid_values: List of valid values for this field
        field_name: Name of the field (for logging)

    Returns:
        Normalized value if a match is found, None otherwise
    """
    if not value:
        return None

    value_lower = value.lower().strip()

    # 1. Check exact match first
    if value_lower in valid_values:
        return value_lower

    # 2. Check manual typo corrections
    if value_lower in TYPO_CORRECTIONS:
        corrected = TYPO_CORRECTIONS[value_lower]
        print(f"   🔧 Corrected '{value}' → '{corrected}' (known alias)")
        return corrected

    # 3. Use fuzzy matching as fallback
    matches = get_close_matches(value_lower, valid_values, n=1, cutoff=0.6)
    if matches:
        corrected = matches[0]
        print(f"   🔧 Fuzzy matched '{value}' → '{corrected}' ({field_name})")
        return corrected

    # 4. No match found - return original (will likely fail but logs the issue)
    print(
        f"   ⚠️  Could not normalize '{value}' for {field_name}. Valid values: {valid_values}"
    )
    return value_lower


def normalize_filters(filters: dict) -> dict:
    """
    Normalize all filter values to match valid database values.

    This handles typos, abbreviations, and variations in user input.
    Note: tenant_id and account_id are system filters, not user-queryable.
    """
    normalized = {}

    for key, value in filters.items():
        if key == "file_type" and value:
            normalized[key] = normalize_filter_value(
                value, VALID_FILE_TYPES, "file_type"
            )
        elif key == "source" and value:
            normalized[key] = normalize_filter_value(value, VALID_SOURCES, "source")
        elif value:  # Keep other fields as-is (file_name, dates)
            normalized[key] = value

    # Remove None values
    return {k: v for k, v in normalized.items() if v is not None}


def date_to_timestamp(date_str: str) -> int:
    """Convert date string to Unix timestamp."""
    return int(datetime.strptime(date_str, "%Y-%m-%d").timestamp())


def connect_to_milvus():
    """Establish connection to Milvus."""
    connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT)
    print(f"Connected to Milvus at {MILVUS_HOST}:{MILVUS_PORT}")


def create_collection(force_recreate: bool = False):
    """Create the production-schema collection with multi-tenancy and file metadata.

    Args:
        force_recreate: If True, drop and recreate the collection even if it exists.
                       If False (default), reuse existing collection.
    """
    # Check if collection already exists
    if utility.has_collection(COLLECTION_NAME):
        if SAFE_MODE and not force_recreate:
            print(f"⚠️  Collection '{COLLECTION_NAME}' already exists. Reusing it.")
            print("   Set SAFE_MODE=False or force_recreate=True to recreate.")
            return Collection(COLLECTION_NAME)
        else:
            utility.drop_collection(COLLECTION_NAME)
            print(f"Dropped existing collection: {COLLECTION_NAME}")

    fields = [
        # Primary key - UUID format
        FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=36),
        # Dense embedding vector (1024 dim)
        FieldSchema(
            name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM
        ),
        # Sparse vector for hybrid search (optional - using placeholder for now)
        # FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
        # Metadata JSON field
        FieldSchema(name="metadata", dtype=DataType.JSON),
        # Source identifier
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=36),
        # Hub identifiers
        FieldSchema(name="hub_id", dtype=DataType.VARCHAR, max_length=36),
        FieldSchema(name="hub_item_id", dtype=DataType.VARCHAR, max_length=36),
        # Multi-tenancy fields
        FieldSchema(name="tenant_id", dtype=DataType.VARCHAR, max_length=36),
        FieldSchema(name="account_id", dtype=DataType.VARCHAR, max_length=36),
        # File metadata
        FieldSchema(name="file_type", dtype=DataType.VARCHAR, max_length=36),
        # file_name with text matching for fuzzy file name filtering
        FieldSchema(
            name="file_name",
            dtype=DataType.VARCHAR,
            max_length=200,
            enable_analyzer=True,
            enable_match=True,
        ),
        # file_name_vector for dense similarity search (typo tolerance)
        FieldSchema(
            name="file_name_vector",
            dtype=DataType.FLOAT_VECTOR,
            dim=FILE_NAME_EMBEDDING_DIM,
        ),
        # file_name_sparse for sparse/lexical search (better for typos)
        FieldSchema(
            name="file_name_sparse",
            dtype=DataType.SPARSE_FLOAT_VECTOR,
        ),
        # Context building layer
        FieldSchema(name="layer", dtype=DataType.INT64),
        # Creation timestamp (Unix epoch)
        FieldSchema(name="created_at", dtype=DataType.INT64),
        # Text content for display
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=5000),
    ]

    schema = CollectionSchema(
        fields,
        description="Production-schema documents with multi-tenancy",
        enable_dynamic_field=True,
    )
    collection = Collection(COLLECTION_NAME, schema)
    print(f"Created collection: {COLLECTION_NAME}")

    # Create index on dense_vector field
    index_params = {
        "metric_type": "COSINE",
        "index_type": "IVF_FLAT",
        "params": {"nlist": 128},
    }
    collection.create_index("dense_vector", index_params)
    print("Created index on dense_vector field")

    # Create index on file_name_vector field for typo-tolerant file name search
    file_name_index_params = {
        "metric_type": "COSINE",
        "index_type": "IVF_FLAT",
        "params": {"nlist": 16},  # Smaller nlist for smaller dataset
    }
    collection.create_index("file_name_vector", file_name_index_params)
    print("Created index on file_name_vector field (dense)")

    # Create index on file_name_sparse field for lexical search
    sparse_index_params = {
        "metric_type": "IP",
        "index_type": "SPARSE_INVERTED_INDEX",
        "params": {"drop_ratio_build": 0.2},
    }
    collection.create_index("file_name_sparse", sparse_index_params)
    print("Created index on file_name_sparse field (sparse)")

    # Create scalar field indexes for filtering
    collection.create_index("hub_item_id", {})
    collection.create_index("tenant_id", {})
    collection.create_index("account_id", {})
    collection.create_index("created_at", {})
    print("Created scalar indexes for filtering")

    return collection


def insert_mock_data(collection: Collection, skip_if_exists: bool = True):
    """Insert mock document data into the collection.

    Args:
        collection: The Milvus collection to insert data into.
        skip_if_exists: If True, skip insertion if collection already has data.
    """
    # Check if collection already has data
    collection.load()
    existing_count = collection.num_entities
    if skip_if_exists and existing_count > 0:
        print(
            f"⚠️  Collection already has {existing_count} entities. Skipping insertion."
        )
        return

    # Use row-based insert format for pymilvus compatibility
    rows = []
    for doc in MOCK_DOCUMENTS:
        # Generate hybrid embeddings for file name
        file_name_emb = get_file_name_embedding(doc["file_name"])
        row = {
            "id": doc["id"],
            "dense_vector": get_mock_embedding(doc["text"]),
            "metadata": doc["metadata"],
            "source": doc["source"],
            "hub_id": doc["hub_id"],
            "hub_item_id": doc["hub_item_id"],
            "tenant_id": doc["tenant_id"],
            "account_id": doc["account_id"],
            "file_type": doc["file_type"],
            "file_name": doc["file_name"],
            "file_name_vector": file_name_emb["dense"],
            "file_name_sparse": sparse_to_dict(file_name_emb["sparse"]),
            "layer": doc["layer"],
            "created_at": date_to_timestamp(doc["created_at"]),
            "text": doc["text"],
        }
        rows.append(row)

    collection.insert(rows)
    collection.flush()
    print(f"✅ Inserted {len(MOCK_DOCUMENTS)} documents into collection")


# --- LLM Filter Extraction (Fallback) ---
def extract_filters_from_query(query: str) -> dict:
    """
    Fallback keyword-based filter extraction when LLM is unavailable.

    Returns a dict with extracted filter parameters:
    - file_type: document type filter
    - source: document source filter
    - date_from, date_to: date range filters

    Note: tenant_id, account_id, and hub_id are system filters, not user-queryable.
    """
    filters = {}
    query_lower = query.lower()

    # File type detection
    if "pdf" in query_lower:
        filters["file_type"] = "pdf"
    elif "word" in query_lower or "docx" in query_lower:
        filters["file_type"] = "docx"
    elif "video" in query_lower or "mp4" in query_lower:
        filters["file_type"] = "mp4"
    elif "audio" in query_lower or "mp3" in query_lower:
        filters["file_type"] = "mp3"
    elif "powerpoint" in query_lower or "pptx" in query_lower or "ppt" in query_lower:
        filters["file_type"] = "pptx"

    # Source detection
    if "local" in query_lower or "desktop" in query_lower or "laptop" in query_lower:
        filters["source"] = "local"
    elif (
        "sharepoint" in query_lower or "cloud" in query_lower or "teams" in query_lower
    ):
        filters["source"] = "sharepoint"

    return filters


def extract_filters_with_llm(query: str) -> dict:
    """
    Extract metadata filters from a natural language query using LLM.

    Uses the configured LLM endpoint to intelligently parse the query
    and extract relevant filter parameters.
    """
    try:
        # Initialize OpenAI client with local LLM endpoint
        client = OpenAI(
            base_url=LLM_BASE_URL,
            api_key=LLM_API_KEY,
        )

        # Calculate date context for the prompt
        from dateutil.relativedelta import relativedelta

        today = datetime.now()
        current_date = today.strftime("%Y-%m-%d")
        current_year = today.year

        # Calculate last month's date range
        last_month = today - relativedelta(months=1)
        last_month_start = last_month.replace(day=1).strftime("%Y-%m-%d")
        # Get last day of last month (first day of this month minus 1 day)
        last_month_end = (today.replace(day=1) - relativedelta(days=1)).strftime(
            "%Y-%m-%d"
        )

        # Calculate this month's range
        this_month_start = today.replace(day=1).strftime("%Y-%m-%d")
        # Get last day of current month
        next_month = today.replace(day=1) + relativedelta(months=1)
        this_month_end = (next_month - relativedelta(days=1)).strftime("%Y-%m-%d")

        # Calculate yesterday
        yesterday = (today - relativedelta(days=1)).strftime("%Y-%m-%d")

        prompt = LLM_FILTER_EXTRACTION_PROMPT.format(
            query=query,
            current_date=current_date,
            current_year=current_year,
            last_month_start=last_month_start,
            last_month_end=last_month_end,
            this_month_start=this_month_start,
            this_month_end=this_month_end,
            yesterday=yesterday,
        )

        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a filter extraction assistant. Output valid JSON only, no explanation.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=256,
        )

        # Extract the response content
        content = response.choices[0].message.content.strip()

        # Handle potential thinking tags from Qwen models
        # Remove <think>...</think> blocks if present
        if "<think>" in content:
            content = re.sub(
                r"<think>.*?</think>", "", content, flags=re.DOTALL
            ).strip()

        # Try to extract JSON from the response
        # Handle cases where model wraps JSON in markdown code blocks
        if "```json" in content:
            json_match = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL)
            if json_match:
                content = json_match.group(1)
        elif "```" in content:
            json_match = re.search(r"```\s*(.*?)\s*```", content, re.DOTALL)
            if json_match:
                content = json_match.group(1)

        # Parse the JSON
        filters = json.loads(content)

        # Validate and clean the filters
        # Note: tenant_id, account_id, hub_id are system filters, not user-queryable
        valid_keys = {
            "source",
            "file_type",
            "file_name",
            "date_from",
            "date_to",
        }
        filters = {k: v for k, v in filters.items() if k in valid_keys and v}

        # Normalize filter values to match valid database values
        filters = normalize_filters(filters)

        return filters

    except Exception as e:
        print(f"⚠️  LLM extraction failed: {e}")
        print("   Falling back to keyword-based extraction...")
        fallback_filters = extract_filters_from_query(query)
        # Also normalize fallback filters
        return normalize_filters(fallback_filters)


def build_milvus_filter_expr(
    filters: dict, collection: Optional[Collection] = None
) -> Optional[str]:
    """Build Milvus filter expression from extracted filters.

    Note: tenant_id, account_id, and hub_id are system-level filters that should be
    added programmatically based on the authenticated user's context,
    not extracted from user queries.

    Args:
        filters: Dictionary of extracted filters
        collection: Optional Milvus collection for file_name dense search correction
    """
    conditions = []

    # Source filter
    if "source" in filters:
        conditions.append(f'source == "{filters["source"]}"')

    # File filters
    if "file_type" in filters:
        conditions.append(f'file_type == "{filters["file_type"]}"')

    if "file_name" in filters:
        file_name_query = filters["file_name"]

        # Use dense search to correct potential typos in file_name
        if collection is not None:
            corrected_file_name = search_similar_file_name(collection, file_name_query)
            if corrected_file_name:
                file_name_query = corrected_file_name

        # Use TEXT_MATCH for fuzzy file name matching (requires enable_match=True on field)
        # TEXT_MATCH tokenizes the field and matches against the search term
        conditions.append(f'TEXT_MATCH(file_name, "{file_name_query}")')

    # Date filters (created_at)
    if "date_from" in filters:
        ts = date_to_timestamp(filters["date_from"])
        conditions.append(f"created_at >= {ts}")

    if "date_to" in filters:
        ts = date_to_timestamp(filters["date_to"])
        conditions.append(f"created_at <= {ts}")

    if conditions:
        return " and ".join(conditions)
    return None


def search_with_filters(collection: Collection, query: str, top_k: int = 5):
    """Search with automatic filter extraction from query."""
    # Extract filters using LLM or mock based on configuration
    if USE_LLM_EXTRACTION:
        print("\n🤖 Using LLM for filter extraction...")
        filters = extract_filters_with_llm(query)
    else:
        print("\n📝 Using keyword-based filter extraction...")
        filters = extract_filters_from_query(query)
    print(f"📋 Extracted filters: {filters}")

    # Build filter expression (pass collection for file_name typo correction via dense search)
    filter_expr = build_milvus_filter_expr(filters, collection)
    print(f"🔍 Milvus filter expression: {filter_expr}")

    # Generate query embedding
    query_embedding = get_mock_embedding(query)

    # Load collection for search
    collection.load()

    # Search parameters
    search_params = {"metric_type": "COSINE", "params": {"nprobe": 10}}

    # Perform search with filters
    results = collection.search(
        data=[query_embedding],
        anns_field="dense_vector",
        param=search_params,
        limit=top_k,
        expr=filter_expr,
        output_fields=[
            "id",
            "tenant_id",
            "account_id",
            "hub_id",
            "source",
            "file_type",
            "file_name",
            "created_at",
            "text",
        ],
    )

    return results


def display_results(results):
    """Display search results."""
    print("\n" + "=" * 60)
    print("🔎 SEARCH RESULTS")
    print("=" * 60)

    for hits in results:
        if not hits:
            print("No results found.")
            return

        for i, hit in enumerate(hits):
            print(f"\n--- Result {i+1} (Score: {hit.score:.4f}) ---")
            print(f"ID: {hit.entity.get('id')}")
            print(f"Tenant: {hit.entity.get('tenant_id')}")
            print(f"Account: {hit.entity.get('account_id')}")
            print(f"Hub: {hit.entity.get('hub_id')}")
            print(f"Source: {hit.entity.get('source')}")
            print(f"File Type: {hit.entity.get('file_type')}")
            file_name = hit.entity.get("file_name")
            if file_name:
                print(f"File Name: {file_name}")
            date_ts = hit.entity.get("created_at")
            if date_ts:
                date_str = datetime.fromtimestamp(date_ts).strftime("%Y-%m-%d")
                print(f"Created: {date_str}")
            print(f"Text: {hit.entity.get('text')[:100]}...")


def print_mock_data_summary():
    """Print a summary of available mock data for reference."""
    print("\n" + "=" * 60)
    print("📊 MOCK DATA SUMMARY (Production Schema)")
    print("=" * 60)
    print(f"\nTotal Documents: {len(MOCK_DOCUMENTS)}")

    print("\nDocuments by Tenant:")
    for tid in VALID_TENANT_IDS:
        count = sum(1 for d in MOCK_DOCUMENTS if d["tenant_id"] == tid)
        print(f"  - {tid}: {count} documents")

    print("\nDocuments by Hub:")
    for hub in VALID_HUB_IDS:
        count = sum(1 for d in MOCK_DOCUMENTS if d["hub_id"] == hub)
        print(f"  - {hub}: {count} documents")

    print("\nDocuments by File Type:")
    for ftype in VALID_FILE_TYPES:
        count = sum(1 for d in MOCK_DOCUMENTS if d["file_type"] == ftype)
        if count > 0:
            print(f"  - {ftype}: {count} documents")

    print("\nDocuments by Source:")
    for src in VALID_SOURCES:
        count = sum(1 for d in MOCK_DOCUMENTS if d["source"] == src)
        if count > 0:
            print(f"  - {src}: {count} documents")

    print("\nDate Range:")
    dates = [d["created_at"] for d in MOCK_DOCUMENTS]
    print(f"  - Earliest: {min(dates)}")
    print(f"  - Latest: {max(dates)}")

    print("\nAll File Names (for TEXT_MATCH testing):")
    for doc in MOCK_DOCUMENTS:
        print(f"  - {doc['id']}: {doc['file_name']} ({doc['created_at']})")


def run_test_queries(collection: Collection):
    """Run predefined test queries with typos and spelling mistakes in file names."""
    test_queries = [
        # === TYPOS IN CLIENT NAMES ===
        # (
        #     "show me the bsaf documents",
        #     "TYPO: 'bsaf' → should match 'basf' (letter swap)",
        # ),
        (
            "find basff requirements",
            "TYPO: 'basff' → should match 'basf' (double letter)",
        ),
        # (
        #     "seimens proposal please",
        #     "TYPO: 'seimens' → should match 'siemens' (ie/ei swap)",
        # ),
        # (
        #     "volswagen files",
        #     "TYPO: 'volswagen' → should match 'volkswagen' (missing k)",
        # ),
        # (
        #     "volkwagen roadmap",
        #     "TYPO: 'volkwagen' → should match 'volkswagen' (missing s)",
        # ),
        # (
        #     "kubernates tutorial",
        #     "TYPO: 'kubernates' → should match 'kubernetes' (a/e swap)",
        # ),
        # (
        #     "kubernetis troubleshooting",
        #     "TYPO: 'kubernetis' → should match 'kubernetes' (i/e swap)",
        # ),
        # === TYPOS IN DOCUMENT TYPES ===
        # (
        #     "financal statements",
        #     "TYPO: 'financal' → should match 'financial' (missing i)",
        # ),
        # (
        #     "complience report",
        #     "TYPO: 'complience' → should match 'compliance' (ie/ia swap)",
        # ),
        # (
        #     "employe handbook",
        #     "TYPO: 'employe' → should match 'employee' (missing e)",
        # ),
        # (
        #     "performace evaluation",
        #     "TYPO: 'performace' → should match 'performance' (missing n)",
        # ),
        # (
        #     "marketng campaign",
        #     "TYPO: 'marketng' → should match 'marketing' (missing i)",
        # ),
        # === CORRECT SPELLINGS (baseline) ===
        # (
        #     "basf requirements",
        #     "CORRECT: exact match for 'basf'",
        # ),
        # (
        #     "siemens proposal",
        #     "CORRECT: exact match for 'siemens'",
        # ),
        # (
        #     "volkswagen roadmap",
        #     "CORRECT: exact match for 'volkswagen'",
        # ),
        # (
        #     "kubernetes deployment",
        #     "CORRECT: exact match for 'kubernetes'",
        # ),
        # === COMBINED: TYPO + FILE TYPE ===
        (
            "bsaf video recording",
            "TYPO + TYPE: 'bsaf' typo + video → basf mp4",
        ),
        # (
        #     "seimens ppt presentation",
        #     "TYPO + TYPE: 'seimens' + 'ppt' → siemens pptx",
        # ),
        # (
        #     "volswagen pdf",
        #     "TYPO + TYPE: 'volswagen' + pdf → volkswagen pdf",
        # ),
        # === COMBINED: TYPO + DATE ===
        # (
        #     "bsaf documents from yesterday",
        #     "TYPO + DATE: 'bsaf' + yesterday",
        # ),
        (
            "seimens files this month",
            "TYPO + DATE: 'seimens' + this month",
        ),
        # === DATE FILTER TESTS (with correct spelling) ===
        (
            "give me about basf documents from yesterday",
            "DATE: basf + yesterday (should return 3 docs)",
        ),
        # (
        #     "all basf files from yesterday",
        #     "DATE: basf + yesterday (should return 3 docs)",
        # ),
        # === COMBINED: TYPO + SOURCE ===
        # (
        #     "volswagen on sharepoint",
        #     "TYPO + SOURCE: 'volswagen' + sharepoint",
        # ),
        # (
        #     "bsaf local files",
        #     "TYPO + SOURCE: 'bsaf' + local",
        # ),
    ]

    print("\n" + "=" * 60)
    print("📝 RUNNING TEST QUERIES")
    print("=" * 60)

    for query, description in test_queries:
        print(f"\n\n{'='*60}")
        print(f"🎯 Query: '{query}'")
        print(f"📌 {description}")
        results = search_with_filters(collection, query)
        display_results(results)


def interactive_mode(collection: Collection):
    """Run interactive query mode for custom testing."""
    print("\n" + "=" * 60)
    print("🔄 INTERACTIVE MODE")
    print("=" * 60)
    print("Enter your queries to test pre-filtering.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            query = input("\n🎯 Enter query: ").strip()
            if not query:
                continue
            if query.lower() in ["quit", "exit", "q"]:
                print("Exiting interactive mode...")
                break

            results = search_with_filters(collection, query)
            display_results(results)

        except KeyboardInterrupt:
            print("\n\nExiting interactive mode...")
            break
        except EOFError:
            break


def cleanup_test_collection():
    """Remove the test collection from Milvus."""
    connect_to_milvus()
    if utility.has_collection(COLLECTION_NAME):
        utility.drop_collection(COLLECTION_NAME)
        print(f"🗑️  Deleted test collection: {COLLECTION_NAME}")
    else:
        print(f"Collection '{COLLECTION_NAME}' does not exist.")
    connections.disconnect("default")


def list_collections():
    """List all collections in Milvus (to verify we're not affecting others)."""
    connect_to_milvus()
    collections = utility.list_collections()
    print(f"\n📋 Existing collections in Milvus: {collections}")
    connections.disconnect("default")
    return collections


def main():
    """Main function to demonstrate query pre-filtering with Milvus."""
    import argparse

    parser = argparse.ArgumentParser(description="Milvus Query Pre-filtering Demo")
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Run in interactive mode for custom queries",
    )
    parser.add_argument(
        "--test-only",
        "-t",
        action="store_true",
        help="Only run predefined test queries",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete the test collection and exit",
    )
    parser.add_argument(
        "--list-collections",
        action="store_true",
        help="List all collections in Milvus and exit",
    )
    parser.add_argument(
        "--force-recreate",
        action="store_true",
        help="Force recreate the collection (drop if exists)",
    )
    args = parser.parse_args()

    # Handle utility commands
    if args.list_collections:
        list_collections()
        return

    if args.cleanup:
        cleanup_test_collection()
        return

    print("🚀 Milvus Query Pre-filtering Demo")
    print("=" * 60)
    print(f"📌 Using collection: {COLLECTION_NAME}")
    print(f"🔒 Safe mode: {SAFE_MODE}")

    # Connect and setup
    connect_to_milvus()
    collection = create_collection(force_recreate=args.force_recreate)
    insert_mock_data(collection)

    # Show data summary
    print_mock_data_summary()

    # Run test queries
    run_test_queries(collection)

    # Interactive mode if requested
    if args.interactive:
        interactive_mode(collection)
    elif not args.test_only:
        print("\n\n💡 Tip: Run with --interactive (-i) flag to test custom queries")

    # Cleanup
    connections.disconnect("default")
    print("\n\n✅ Demo complete!")


if __name__ == "__main__":
    main()
