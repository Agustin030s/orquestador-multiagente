"""Configuración central: todo se lee del `.env` con un valor por defecto.

Las API keys NO se guardan en Settings: las leen los SDK directamente del
entorno. Así nunca terminan en un log, en una traza ni en un `repr()`.
"""
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
# Se carga el .env del proyecto (no el del directorio actual), así los scripts
# y el notebook ven la misma configuración aunque se lancen desde otra carpeta.
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data" / "contracts"
EVAL_DIR = BASE_DIR / "eval"
GROUND_TRUTH_PATH = EVAL_DIR / "ground_truth.json"
DOCS_DIR = BASE_DIR / "docs"
TRAZAS_DIR = DOCS_DIR / "trazas"


def _int(nombre: str, defecto: int) -> int:
    valor = os.getenv(nombre, "").split("#")[0].strip()
    return int(valor) if valor else defecto


def _str(nombre: str, defecto: str) -> str:
    # Se descarta un comentario al final de la línea (ej. "TAVILY_API_KEY=  # opcional").
    valor = os.getenv(nombre, "").split("#")[0].strip()
    return valor or defecto


@dataclass(frozen=True)
class Settings:
    llm_provider: str = field(default_factory=lambda: _str("LLM_PROVIDER", "anthropic").lower())
    # Sonnet razona y redacta (supervisor, sintetizador); Haiku hace las tareas
    # acotadas (especialistas ReAct, juez). Verificar los IDs vigentes en
    # https://platform.claude.com/docs/en/about-claude/models
    supervisor_model: str = field(default_factory=lambda: _str("SUPERVISOR_MODEL", "claude-sonnet-5-5"))
    specialist_model: str = field(default_factory=lambda: _str("SPECIALIST_MODEL", "claude-haiku-5-5"))
    # Solo si LLM_PROVIDER=openai (alternativa opcional).
    openai_supervisor_model: str = field(default_factory=lambda: _str("OPENAI_SUPERVISOR_MODEL", "gpt-4.1"))
    openai_specialist_model: str = field(default_factory=lambda: _str("OPENAI_SPECIALIST_MODEL", "gpt-4.1-mini"))
    max_tokens: int = field(default_factory=lambda: _int("MAX_TOKENS", 8192))

    # Embeddings: SIEMPRE Voyage AI. El mismo modelo en la ingesta y en la consulta.
    embedding_model: str = field(default_factory=lambda: _str("EMBEDDING_MODEL", "voyage-4"))
    chroma_dir: Path = field(default_factory=lambda: Path(_str("CHROMA_DIR", str(BASE_DIR / "chroma_db"))))
    collection_name: str = field(default_factory=lambda: _str("COLLECTION_NAME", "contratos_conectanet"))

    # Límites que garantizan que el sistema TERMINA (ver agents/supervisor_agent.py).
    max_steps: int = field(default_factory=lambda: _int("MAX_STEPS", 12))
    max_revisions: int = field(default_factory=lambda: _int("MAX_REVISIONS", 2))
    recursion_limit: int = field(default_factory=lambda: _int("RECURSION_LIMIT", 25))
    # Pasos internos (llamadas al LLM) del bucle ReAct de cada especialista.
    max_agent_steps: int = field(default_factory=lambda: _int("MAX_AGENT_STEPS", 6))
    # Nota mínima (1 a 5) que el juez LLM exige en cada criterio para aprobar.
    min_judge_score: int = field(default_factory=lambda: _int("MIN_JUDGE_SCORE", 3))
    # Grounding se exige más alto: en un análisis de contratos, un dato sin respaldo
    # es peor que una redacción mejorable. Nunca queda por debajo de MIN_JUDGE_SCORE.
    min_grounding_score: int = field(default_factory=lambda: _int("MIN_GROUNDING_SCORE", 4))

    @property
    def usa_tavily(self) -> bool:
        return bool(_str("TAVILY_API_KEY", ""))

    @property
    def modelos(self) -> dict[str, str]:
        if self.llm_provider == "openai":
            return {"supervisor": self.openai_supervisor_model, "especialista": self.openai_specialist_model}
        return {"supervisor": self.supervisor_model, "especialista": self.specialist_model}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
