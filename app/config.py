import os
import re
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

# Rule #2: Reject any secret environment variable accidentally exposed via public frontend prefixes
FORBIDDEN_PUBLIC_PATTERNS = re.compile(r"(SECRET|PASSWORD|PRIVATE|MONGO|API_KEY|TOKEN)", re.IGNORECASE)
for _env_key in os.environ:
    if (_env_key.startswith("VITE_") or _env_key.startswith("NEXT_PUBLIC_")) and FORBIDDEN_PUBLIC_PATTERNS.search(_env_key):
        raise RuntimeError(f'Security violation: Secret env variable "{_env_key}" uses a public browser prefix.')

PLACEHOLDER_REGEX = re.compile(
    r"(replace_with|your_openai_api_key|your_ml_service|your_jwt_secret|changeme|example|test_key)",
    re.IGNORECASE,
)


class Settings(BaseModel):
    env: Literal["development", "test", "production"] = Field(default="development")
    port: int = Field(default=8000, ge=1, le=65535)
    backend_url: str = Field(default="http://localhost:5001,http://localhost:5000")
    ml_service_api_key: str = Field(..., min_length=32)

    chroma_persist_dir: str = Field(default=".chroma")
    chroma_collection: str = Field(default="verity_chunks")

    embedding_provider: Literal["local", "onnx", "openai"] = Field(default="local")
    llm_provider: Literal["auto", "openai", "ollama", "extractive"] = Field(default="auto")

    openai_api_key: Optional[str] = Field(default=None)
    openai_base_url: Optional[str] = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")
    openai_stt_model: str = Field(default="whisper-1")
    openai_embedding_model: str = Field(default="text-embedding-3-small")

    ollama_base_url: Optional[str] = Field(default=None)
    ollama_model: str = Field(default="llama3.2")

    top_k: int = Field(default=5, ge=1, le=12)
    similarity_threshold: float = Field(default=0.22, ge=0.05, le=0.95)

    @property
    def is_prod(self) -> bool:
        return self.env == "production"

    @property
    def backend_origins(self) -> list[str]:
        return [o.strip() for o in self.backend_url.split(",") if o.strip()]

    @property
    def has_valid_openai_key(self) -> bool:
        if not self.openai_api_key:
            return False
        cleaned = self.openai_api_key.strip()
        return len(cleaned) >= 20 and not PLACEHOLDER_REGEX.search(cleaned)


def load_settings(environ: Optional[dict[str, str]] = None) -> Settings:
    src = environ if environ is not None else os.environ
    raw_env = (src.get("ENV") or src.get("NODE_ENV") or "development").strip().lower()
    raw_embed = (src.get("EMBEDDING_PROVIDER") or src.get("EMBEDDING_MODEL") or "local").strip().lower()
    if raw_embed == "sentence-transformers":
        raw_embed = "onnx"
    elif raw_embed not in ("local", "onnx", "openai"):
        raw_embed = "local"

    try:
        cfg = Settings(
            env=raw_env,  # type: ignore[arg-type]
            port=int(src.get("PORT", "8000")),
            backend_url=src.get("BACKEND_URL", "http://localhost:5001,http://localhost:5000"),
            ml_service_api_key=src.get("ML_SERVICE_API_KEY", ""),
            chroma_persist_dir=src.get("CHROMA_PERSIST_DIR", ".chroma"),
            chroma_collection=src.get("CHROMA_COLLECTION", "verity_chunks"),
            embedding_provider=raw_embed,  # type: ignore[arg-type]
            llm_provider=(src.get("LLM_PROVIDER", "auto").strip().lower()),  # type: ignore[arg-type]
            openai_api_key=src.get("OPENAI_API_KEY") or None,
            openai_base_url=src.get("OPENAI_BASE_URL") or None,
            openai_model=src.get("OPENAI_MODEL", "gpt-4o-mini"),
            openai_stt_model=src.get("OPENAI_STT_MODEL", "whisper-1"),
            openai_embedding_model=src.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            ollama_base_url=src.get("OLLAMA_BASE_URL") or None,
            ollama_model=src.get("OLLAMA_MODEL", "llama3.2"),
            top_k=int(src.get("TOP_K", "5")),
            similarity_threshold=float(src.get("SIMILARITY_THRESHOLD", "0.22")),
        )
    except ValidationError as exc:
        issues = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
        raise RuntimeError(f"Invalid ML Service environment configuration: {issues}") from exc

    if cfg.is_prod:
        validate_prod_env(cfg)
    return cfg


def validate_prod_env(cfg: Settings) -> bool:
    """Rule #20: Production configuration audit check."""
    errors: list[str] = []

    if PLACEHOLDER_REGEX.search(cfg.ml_service_api_key):
        errors.append("ML_SERVICE_API_KEY uses a placeholder/test value.")

    if not cfg.backend_origins or any(o == "*" or "localhost" in o or "127.0.0.1" in o for o in cfg.backend_origins):
        errors.append("BACKEND_URL in production must list explicit internal/https origins (no '*' or localhost).")

    if cfg.embedding_provider == "openai" and not cfg.has_valid_openai_key:
        errors.append("EMBEDDING_PROVIDER=openai requires a valid live OPENAI_API_KEY.")

    if cfg.llm_provider == "openai" and not cfg.has_valid_openai_key:
        errors.append("LLM_PROVIDER=openai requires a valid live OPENAI_API_KEY.")

    if errors:
        joined = "\n- ".join(errors)
        raise RuntimeError(f"ML Service production configuration audit failed:\n- {joined}")
    return True
