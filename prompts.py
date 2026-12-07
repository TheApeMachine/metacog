from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import yaml


DEFAULT_PROMPTS_PATH = Path(__file__).resolve().parent / "prompts.yml"


class PromptStore:
    """Loads and hot-reloads all model/evaluator/memory prompts from a YAML file."""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path).resolve() if path else DEFAULT_PROMPTS_PATH
        self.data: Dict[str, Any] = {}
        self.reload()

    def reload(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(f"Prompts YAML file not found: {self.path}")
        raw = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected top-level mapping in {self.path}")
        self.data = raw

    def get(self, dotted_key: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in dotted_key.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return default
        return cur

    def render(self, dotted_key: str, **kwargs: Any) -> str:
        tmpl = self.get(dotted_key)
        if not isinstance(tmpl, str):
            raise KeyError(f"Prompt key '{dotted_key}' missing or not a string in {self.path}")
        if not kwargs:
            return tmpl
        # Replace only known `{identifier}` placeholders so literal JSON braces in YAML never need escaping.
        return re.sub(
            r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}",
            lambda m: str(kwargs[m.group(1)]) if m.group(1) in kwargs else m.group(0),
            tmpl,
        )

    def jev_dimensions(self) -> List[Tuple[str, str, str]]:
        dims = self.get("jev.dimensions", [])
        return [(str(d["key"]), str(d["label"]), str(d["instructions"])) for d in dims]

    def jev_core_keys(self, deep: bool = True) -> Set[str]:
        key = "jev.core_deep_keys" if deep else "jev.core_concise_keys"
        return {str(k) for k in self.get(key, [])}


_DEFAULT_STORE: Optional[PromptStore] = None


def get_default_prompts(path: Optional[str | Path] = None) -> PromptStore:
    global _DEFAULT_STORE
    if path is not None:
        _DEFAULT_STORE = PromptStore(path)
    elif _DEFAULT_STORE is None:
        _DEFAULT_STORE = PromptStore(DEFAULT_PROMPTS_PATH)
    return _DEFAULT_STORE
