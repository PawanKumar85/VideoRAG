"""Runtime configuration, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_str(keys: tuple[str, ...], default: str) -> str:
    for k in keys:
        val = os.environ.get(k)
        if val is not None and val.strip():
            return val.strip()
    return default


def _env_int(keys: tuple[str, ...], default: int) -> int:
    for k in keys:
        val = os.environ.get(k)
        if val is not None and val.strip():
            try:
                return int(val.strip())
            except ValueError:
                pass
    return default


def _env_optional_str(keys: tuple[str, ...]) -> str | None:
    for k in keys:
        val = os.environ.get(k)
        if val is not None and val.strip():
            return val.strip()
    return None


def _read_dotenv(env_path: Path | None = None) -> dict[str, str]:
    """Read key=value pairs from .env without mutating os.environ."""
    candidates = (
        [env_path]
        if env_path
        else [
            Path(".env"),
            Path.cwd() / ".env",
            Path(__file__).resolve().parent.parent.parent / ".env",
        ]
    )
    loaded: dict[str, str] = {}
    for path in candidates:
        if path and path.is_file():
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("\"'")
                    if key:
                        loaded[key] = val
            except Exception:
                pass
            break
    return loaded


# Note: .env is loaded explicitly inside Config.from_env() to avoid import-time side effects.


@dataclass(frozen=True)
class Config:
    # Where the library (chunks, vectors, media) is persisted.
    data_dir: Path = Path("data")

    # "hashing" (offline, lexical-ish, for dev/tests) or "st:<sentence-transformers model>".
    embedder: str = "hashing"

    # Chunking. Tokens are approximated (see chunking.approx_tokens).
    chunk_max_tokens: int = 300
    chunk_overlap_tokens: int = 40

    # Retrieval.
    rrf_k: int = 60
    candidate_k: int = 50
    quantize: bool = False

    # Dense cosine below this => the answerer abstains. None => embedder default.
    min_dense_score: float | None = None

    # Reranking: None | "proximity" | "ce" | "cross-encoder" | "ce:<model>".
    reranker: str | None = None
    rerank_top_n: int = 20

    # Loaded via Config.from_env() (plain defaults here so Config() is deterministic in tests):
    whisper_model: str = "base"
    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5:3b-instruct"
    llm_host: str = "http://localhost:11434"
    llm_api_key: str | None = None
    llm_max_tokens: int = 400

    # Provider-specific default models & endpoints:
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b-instruct"
    openrouter_model: str = "anthropic/claude-3.5-sonnet"
    huggingface_model: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    groq_model: str = "llama-3.3-70b-versatile"
    anthropic_model: str = "claude-3-5-haiku-latest"

    def resolve_llm_model(self) -> str:
        """Resolve effective model string with appropriate provider prefix."""
        provider = (self.llm_provider or "").lower().strip()
        model = self.llm_model or ""
        placeholders = {"", "default", "qwen2.5:3b-instruct", "qwen3:1.7b", "llama3:8b"}

        provider_map: dict[str, tuple[str, str, tuple[str, ...]]] = {
            "ollama": ("ollama:", self.ollama_model, ("ollama:",)),
            "openrouter": ("openrouter:", self.openrouter_model, ("openrouter:",)),
            "huggingface": ("hf:", self.huggingface_model, ("hf:", "huggingface:")),
            "hf": ("hf:", self.huggingface_model, ("hf:", "huggingface:")),
            "groq": ("groq:", self.groq_model, ("groq:",)),
            "anthropic": ("anthropic:", self.anthropic_model, ("anthropic:",)),
        }

        spec = provider_map.get(provider)
        if not spec:
            return model

        prefix, default_model, valid_prefixes = spec
        use_default = (model in {"", "default"}) if provider == "ollama" else (model in placeholders)
        chosen = default_model if use_default else model
        return chosen if chosen.startswith(valid_prefixes) else f"{prefix}{chosen}"



    @classmethod
    def from_env(cls, env_file: Path | str | None = None) -> "Config":
        env = {**_read_dotenv(Path(env_file) if env_file else None), **os.environ}
        d = cls()
        min_score = env.get("VIDSEARCH_MIN_DENSE_SCORE")

        provider = (
            env.get("VIDSEARCH_LLM_PROVIDER")
            or env.get("LLM_PROVIDER")
            or env.get("PROVIDER")
            or d.llm_provider
        )
        model = (
            env.get("VIDSEARCH_LLM_MODEL")
            or env.get("LLM_MODEL")
            or env.get("MODEL")
            or env.get("model")
            or d.llm_model
        )
        host = (
            env.get("LLM_HOST")
            or env.get("HOST")
            or env.get("host")
            or env.get("OLLAMA_HOST")
            or d.llm_host
        )
        api_key = (
            env.get("LLM_API_KEY")
            or env.get("API_KEY")
            or env.get("api_key")
            or env.get("GROQ_API_KEY")
            or env.get("OPENROUTER_API_KEY")
            or env.get("HF_TOKEN")
            or env.get("ANTHROPIC_API_KEY")
            or d.llm_api_key
        )
        ollama_model = env.get("OLLAMA_MODEL", d.ollama_model)
        openrouter_model = env.get("OPENROUTER_MODEL", d.openrouter_model)
        huggingface_model = env.get("HF_MODEL", d.huggingface_model)
        groq_model = env.get("GROQ_MODEL", d.groq_model)
        anthropic_model = env.get("ANTHROPIC_MODEL", d.anthropic_model)

        if provider == "groq" and (env.get("GROQ_MODEL") or not env.get("VIDSEARCH_LLM_MODEL")):
            model = groq_model if (env.get("GROQ_MODEL") or model == d.llm_model) else model
        elif provider == "openrouter" and (env.get("OPENROUTER_MODEL") or not env.get("VIDSEARCH_LLM_MODEL")):
            model = openrouter_model if (env.get("OPENROUTER_MODEL") or model == d.llm_model) else model
        elif provider in {"huggingface", "hf"} and (env.get("HF_MODEL") or not env.get("VIDSEARCH_LLM_MODEL")):
            model = huggingface_model if (env.get("HF_MODEL") or model == d.llm_model) else model
        elif provider == "anthropic" and (env.get("ANTHROPIC_MODEL") or not env.get("VIDSEARCH_LLM_MODEL")):
            model = anthropic_model if (env.get("ANTHROPIC_MODEL") or model == d.llm_model) else model
        elif provider == "ollama" and env.get("OLLAMA_MODEL"):
            model = ollama_model

        max_tokens_raw = (
            env.get("VIDSEARCH_LLM_MAX_TOKENS")
            or env.get("LLM_MAX_TOKENS")
            or env.get("MAX_TOKENS")
        )
        max_tokens = int(max_tokens_raw) if max_tokens_raw else d.llm_max_tokens

        return cls(
            data_dir=Path(env.get("VIDSEARCH_DATA_DIR", str(d.data_dir))),
            embedder=env.get("VIDSEARCH_EMBEDDER", d.embedder),
            chunk_max_tokens=int(env.get("VIDSEARCH_CHUNK_TOKENS", d.chunk_max_tokens)),
            chunk_overlap_tokens=int(
                env.get("VIDSEARCH_CHUNK_OVERLAP", d.chunk_overlap_tokens)
            ),
            rrf_k=int(env.get("VIDSEARCH_RRF_K", d.rrf_k)),
            candidate_k=int(env.get("VIDSEARCH_CANDIDATE_K", d.candidate_k)),
            quantize=env.get("VIDSEARCH_QUANTIZE", str(d.quantize)).strip().lower() in {"1", "true", "yes", "on"},
            min_dense_score=float(min_score) if min_score else None,
            reranker=env.get("VIDSEARCH_RERANKER", d.reranker),
            rerank_top_n=int(env.get("VIDSEARCH_RERANK_TOP_N", d.rerank_top_n)),
            whisper_model=env.get("VIDSEARCH_WHISPER_MODEL", d.whisper_model),
            llm_provider=provider,
            llm_model=model,
            llm_host=host,
            llm_api_key=api_key,
            llm_max_tokens=max_tokens,
            ollama_host=env.get("OLLAMA_HOST", host),
            ollama_model=env.get("OLLAMA_MODEL", d.ollama_model),
            openrouter_model=env.get("OPENROUTER_MODEL", d.openrouter_model),
            huggingface_model=env.get("HF_MODEL", d.huggingface_model),
            groq_model=env.get("GROQ_MODEL", d.groq_model),
            anthropic_model=env.get("ANTHROPIC_MODEL", d.anthropic_model),
        )

