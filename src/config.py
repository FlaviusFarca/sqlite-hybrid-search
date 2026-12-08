from pathlib import Path

DATA_DIR = Path("data/scifact")
ARTIFACTS_DIR = Path("artifacts")
REPORTS_DIR = Path("reports")

DB_PATH = ARTIFACTS_DIR / "index.db"
EMBEDDINGS_PATH = ARTIFACTS_DIR / "embeddings.npy"
DOC_IDS_PATH = ARTIFACTS_DIR / "doc_ids.json"
ONNX_DIR = ARTIFACTS_DIR / "onnx"
ONNX_BI_ENCODER_DIR = ONNX_DIR / "bge-small-en-v1.5"
ONNX_CROSS_ENCODER_DIR = ONNX_DIR / "ms-marco-MiniLM-L-6-v2"
ONNX_MXBAI_CROSS_ENCODER_DIR = ONNX_DIR / "mxbai-rerank-xsmall-v1"

BEIR_SCIFACT_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
)

BI_ENCODER_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MXBAI_CROSS_ENCODER_MODEL = "mixedbread-ai/mxbai-rerank-xsmall-v1"

RRF_K = 60
HYBRID_CANDIDATES = 50
DEFAULT_RERANK_TOP_N = 25
DEFAULT_RERANK_MAX_LENGTH = 512
DEFAULT_TITLE_WEIGHT = 1.0
DEFAULT_W_DENSE = 0.5
INDEX_BATCH_SIZE = 32
RERANK_BATCH_SIZE = 16
