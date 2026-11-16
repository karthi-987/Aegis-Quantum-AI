"""
Explanation Registry Module for Aegis Quantum AI XAI Framework (Task 7.1).

Implements plugin architecture for registering, discovering, managing, and lazy-loading
explanation algorithms (SHAP, LIME, Attention, Integrated Gradients, GradCAM, Saliency, etc.).
"""

import importlib
import inspect
from typing import Dict, Any, List, Optional, Callable, Type, Union
from app.core.logging import logger


class ExplainerRegistration:
    """Container for explainer metadata in registry."""

    def __init__(
        self,
        name: str,
        target: Union[Type, Callable, str],
        priority: int = 0,
        aliases: Optional[List[str]] = None,
        version: str = "1.0.0",
        is_lazy: bool = False,
        import_path: Optional[str] = None,
    ):
        self.name = name
        self.target = target
        self.priority = priority
        self.aliases = aliases or []
        self.version = version
        self.is_lazy = is_lazy
        self.import_path = import_path
        self._resolved_target: Optional[Union[Type, Callable]] = target if not is_lazy else None

    def get_target(self) -> Union[Type, Callable]:
        """Resolves target object if lazy-loaded."""
        if self._resolved_target is not None:
            return self._resolved_target

        if self.is_lazy and self.import_path:
            module_name, attr_name = self.import_path.rsplit(".", 1)
            mod = importlib.import_module(module_name)
            self._resolved_target = getattr(mod, attr_name)
            return self._resolved_target

        raise ValueError(f"Target for explainer '{self.name}' could not be resolved.")


class ExplanationRegistry:
    """
    Central Plugin Registry for XAI Algorithms.

    Manages registration, discovery, versioning, priority ordering, aliases,
    and lazy loading of explanation algorithms.
    """

    _registry: Dict[str, ExplainerRegistration] = {}
    _aliases: Dict[str, str] = {}
    _default_explainer: Optional[str] = None

    @classmethod
    def register(
        cls,
        name: str,
        target: Union[Type, Callable],
        priority: int = 0,
        aliases: Optional[List[str]] = None,
        version: str = "1.0.0",
        default: bool = False,
        overwrite: bool = False,
    ) -> None:
        """
        Registers an explanation algorithm class or function.

        Parameters
        ----------
        name : str
        target : Union[Type, Callable]
        priority : int, default=0
        aliases : Optional[List[str]], default=None
        version : str, default='1.0.0'
        default : bool, default=False
        overwrite : bool, default=False
        """
        norm_name = name.lower()
        if norm_name in cls._registry and not overwrite:
            raise ValueError(f"Explainer '{name}' is already registered. Set overwrite=True to replace.")

        reg = ExplainerRegistration(
            name=name,
            target=target,
            priority=priority,
            aliases=aliases,
            version=version,
            is_lazy=False,
        )
        cls._registry[norm_name] = reg

        if aliases:
            for alias in aliases:
                cls._aliases[alias.lower()] = norm_name

        if default or cls._default_explainer is None:
            cls._default_explainer = norm_name

        logger.debug(f"[ExplanationRegistry] Registered explainer '{name}' (v{version}, priority={priority})")

    @classmethod
    def lazy_load(
        cls,
        name: str,
        import_path: str,
        priority: int = 0,
        aliases: Optional[List[str]] = None,
        version: str = "1.0.0",
    ) -> None:
        """Registers an explainer for lazy loading on first access."""
        norm_name = name.lower()
        reg = ExplainerRegistration(
            name=name,
            target=import_path,
            priority=priority,
            aliases=aliases,
            version=version,
            is_lazy=True,
            import_path=import_path,
        )
        cls._registry[norm_name] = reg
        if aliases:
            for alias in aliases:
                cls._aliases[alias.lower()] = norm_name

    @classmethod
    def unregister(cls, name: str) -> bool:
        """Unregisters an explainer by name or alias."""
        norm_name = cls._aliases.get(name.lower(), name.lower())
        if norm_name in cls._registry:
            reg = cls._registry.pop(norm_name)
            for alias in reg.aliases:
                cls._aliases.pop(alias.lower(), None)
            if cls._default_explainer == norm_name:
                cls._default_explainer = next(iter(cls._registry.keys()), None)
            return True
        return False

    @classmethod
    def update(cls, name: str, **kwargs) -> None:
        """Updates attributes of an already registered explainer."""
        norm_name = cls._aliases.get(name.lower(), name.lower())
        if norm_name not in cls._registry:
            raise KeyError(f"Explainer '{name}' not found in registry.")

        reg = cls._registry[norm_name]
        for k, v in kwargs.items():
            if hasattr(reg, k):
                setattr(reg, k, v)

    @classmethod
    def lookup(cls, name: str) -> Union[Type, Callable]:
        """Look up and resolve target explainer by name or alias."""
        norm_name = cls._aliases.get(name.lower(), name.lower())
        if norm_name not in cls._registry:
            raise KeyError(f"Explainer '{name}' not found in registry. Registered: {cls.list_explainers()}")
        return cls._registry[norm_name].get_target()

    @classmethod
    def list_explainers(cls) -> List[Dict[str, Any]]:
        """Returns sorted list of registered explainers by priority (descending)."""
        explainers = sorted(cls._registry.values(), key=lambda r: r.priority, reverse=True)
        return [
            {
                "name": r.name,
                "priority": r.priority,
                "aliases": r.aliases,
                "version": r.version,
                "is_lazy": r.is_lazy,
                "is_default": (r.name.lower() == cls._default_explainer),
            }
            for r in explainers
        ]

    @classmethod
    def set_default(cls, name: str) -> None:
        """Sets default explainer algorithm."""
        norm_name = cls._aliases.get(name.lower(), name.lower())
        if norm_name not in cls._registry:
            raise KeyError(f"Explainer '{name}' not found in registry.")
        cls._default_explainer = norm_name

    @classmethod
    def get_default(cls) -> Union[Type, Callable]:
        """Retrieves target of default explainer."""
        if cls._default_explainer is None or cls._default_explainer not in cls._registry:
            raise RuntimeError("No default explainer is set in ExplanationRegistry.")
        return cls._registry[cls._default_explainer].get_target()

    @classmethod
    def dynamic_load(cls, module_path: str) -> None:
        """Dynamically imports a Python module to execute registration side effects."""
        importlib.import_module(module_path)

    @classmethod
    def clear(cls) -> None:
        """Clears all registered explainers."""
        cls._registry.clear()
        cls._aliases.clear()
        cls._default_explainer = None


def register_explainer(
    name: str,
    priority: int = 0,
    aliases: Optional[List[str]] = None,
    version: str = "1.0.0",
    default: bool = False,
) -> Callable:
    """Decorator for registering an explainer class or function."""

    def decorator(cls_or_func: Union[Type, Callable]) -> Union[Type, Callable]:
        ExplanationRegistry.register(
            name=name,
            target=cls_or_func,
            priority=priority,
            aliases=aliases,
            version=version,
            default=default,
            overwrite=True,
        )
        return cls_or_func

    return decorator
