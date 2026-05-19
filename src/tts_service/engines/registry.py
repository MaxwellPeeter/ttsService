"""Engine registry for managing multiple TTS engine instances."""

from typing import Dict, Optional

from .base import BaseTTSEngine


class EngineRegistry:
    """Registry of TTS engine instances.

    Usage:
        registry = EngineRegistry()
        registry.register("kokoro", KokoroEngine())
        engine = registry.get("kokoro")
        engine.load()
    """

    def __init__(self):
        self._engines: Dict[str, BaseTTSEngine] = {}
        self._default: Optional[str] = None

    def register(self, name: str, engine: BaseTTSEngine) -> None:
        """Register an engine instance."""
        self._engines[name] = engine
        if self._default is None:
            self._default = name

    def unregister(self, name: str) -> None:
        """Remove an engine from the registry."""
        self._engines.pop(name, None)
        if self._default == name:
            remaining = list(self._engines.keys())
            self._default = remaining[0] if remaining else None

    def get(self, name: Optional[str] = None) -> BaseTTSEngine:
        """Get an engine by name, or the default engine."""
        if name is None:
            name = self._default
        if name is None or name not in self._engines:
            available = list(self._engines.keys())
            raise KeyError(f"Engine '{name}' not found. Available: {available}")
        return self._engines[name]

    def get_default(self) -> BaseTTSEngine:
        """Get the default engine."""
        if self._default is None:
            raise RuntimeError("No engines registered")
        return self._engines[self._default]

    def list_engines(self) -> Dict[str, dict]:
        """List all registered engines with metadata."""
        return {
            name: {
                "name": eng.get_meta().name,
                "version": eng.get_meta().version,
                "description": eng.get_meta().description,
                "supported_languages": eng.get_languages(),
                "loaded": eng.model_loaded if hasattr(eng, "model_loaded") else False,
            }
            for name, eng in self._engines.items()
        }

    @property
    def default_name(self) -> Optional[str]:
        return self._default

    @default_name.setter
    def default_name(self, name: str) -> None:
        if name not in self._engines:
            raise KeyError(f"Engine '{name}' not registered")
        self._default = name

    def __contains__(self, name: str) -> bool:
        return name in self._engines

    def __len__(self) -> int:
        return len(self._engines)


# Global registry instance
registry = EngineRegistry()
