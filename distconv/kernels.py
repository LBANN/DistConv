"""
Registry of custom kernels for the local phases of distributed ops.

DistConv implements a distributed op as a sequence of local phases with communication in between
(e.g., group norm computes local statistics, merges them across shards, then normalizes with the
global statistics). Each local phase has a default implementation in plain PyTorch, and users may
register custom kernels for it. DistConv owns the communication; a custom kernel only ever sees
local (unwrapped) tensors.

A phase is declared by decorating its default implementation with ``@phase(name)``, which
returns a ``Phase``. Calling the phase selects the highest-priority registered kernel whose
predicate accepts the call's arguments, or the default if none does. Among kernels of equal
priority, the most recently registered one is tried first. Custom kernels are registered with
``Phase.register``, either directly or as a decorator::

    from distconv.norm import group_norm_stats

    @group_norm_stats.register(predicate=lambda x, num_groups: x.is_cuda)
    def my_group_norm_stats(x, num_groups):
        ...

Phases can also be looked up by name with ``get_phase`` (e.g., ``get_phase("group_norm.stats")``).

Contract for registered kernels:

* A kernel is called with exactly the arguments of the phase (see the phase's docstring, which is
  that of its default, for its signature and semantics) and must return results with the dtypes, shapes, and memory formats
  that the phase specifies, so that kernels can be mixed freely, e.g., a forward pass using one
  kernel and its backward pass another.
* A predicate is called with the same arguments as the kernel and must depend only on their
  metadata (shapes, dtypes, memory formats, devices, and non-tensor arguments). Under
  ``torch.compile``, phases are selected once while tracing and the selection is not re-checked
  when the compiled graph runs. Exceptions raised by a predicate propagate.
* A kernel must be traceable by ``torch.compile`` if it is to be used in a compiled region, e.g.,
  a ``torch.library.custom_op`` with a fake implementation or a ``torch.library.triton_op``. The
  phases are called below autograd, so a kernel needs no autograd formula.
* Exceptions raised by a kernel propagate; there is no automatic retry with another kernel. A
  kernel that wants to fall back on failure may call ``phase.default`` itself.

Registration is not thread safe and is expected to happen at import or setup time.
"""

import functools
import itertools
import math
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

__all__ = [
    "KernelHandle",
    "Phase",
    "default_kernels",
    "get_phase",
    "phase",
    "phases",
]


@dataclass
class _Entry:
    impl: Callable
    predicate: Optional[Callable]
    priority: float
    name: str
    # Registration order, so that later registrations win ties
    order: int = field(default_factory=itertools.count().__next__)


_PHASES: Dict[str, "Phase"] = {}

# Depth of nested default_kernels() scopes; registered kernels are ignored while positive
_defaults_only = 0


class KernelHandle:
    """Handle to a registered kernel, which can be removed with ``remove()``."""

    def __init__(self, phase: "Phase", entry: _Entry):
        self._phase = phase
        self._entry = entry

    def remove(self) -> None:
        """Unregister the kernel. Removing it more than once has no effect."""
        entries = self._phase._entries
        if self._entry in entries:
            entries.remove(self._entry)


class Phase:
    """
    A local phase of a distributed op, with a default implementation and registered custom
    kernels. Created with the ``phase`` decorator; calling it runs the selected implementation.

    Attributes:
        name (str): The phase name, e.g., "group_norm.stats".
        default (Callable): The default implementation.
    """

    def __init__(self, name: str, default: Callable):
        self.name = name
        self.default = default
        self._entries: List[_Entry] = []
        functools.update_wrapper(self, default)

    def __repr__(self) -> str:
        return f"<distconv kernel phase {self.name!r}>"

    def __call__(self, *args, **kwargs):
        """Call the implementation selected for the given arguments."""
        return self.select(*args, **kwargs)(*args, **kwargs)

    def select(self, *args, **kwargs) -> Callable:
        """
        Return the implementation to use for the given arguments: the first registered kernel
        whose predicate accepts them, or the default.
        """
        if not _defaults_only:
            for entry in tuple(self._entries):
                if entry.predicate is None or entry.predicate(*args, **kwargs):
                    return entry.impl
        return self.default

    def register(
        self,
        impl: Optional[Callable] = None,
        *,
        predicate: Optional[Callable] = None,
        priority: float = 0,
        name: Optional[str] = None,
    ):
        """
        Register a custom kernel for this phase. May be used as a decorator, in which case the
        decorated function is returned unchanged and the registration is permanent; call it
        directly to get a handle for removing the kernel.

        Args:
            impl (Callable, optional): The kernel, called with the phase's arguments.
            predicate (Callable, optional): Called with the phase's arguments; the kernel is used
                only if it returns True. None accepts every call.
            priority (float): Kernels with higher priority are tried first. Defaults to 0. Must
                not be NaN.
            name (str, optional): A name for diagnostics. Defaults to the kernel's qualified
                name.

        Returns:
            KernelHandle: A handle for removing the kernel, or a decorator if ``impl`` is None.

        Raises:
            ValueError: If ``priority`` is NaN.
        """
        if math.isnan(priority):
            raise ValueError("DistConv: kernel priority must not be NaN")

        def register(impl: Callable) -> KernelHandle:
            entry = _Entry(
                impl,
                predicate,
                priority,
                name or getattr(impl, "__qualname__", repr(impl)),
            )
            self._entries.append(entry)
            self._entries.sort(key=lambda e: (-e.priority, -e.order))
            return KernelHandle(self, entry)

        if impl is not None:
            return register(impl)

        def decorator(impl: Callable) -> Callable:
            register(impl)
            return impl

        return decorator

    def kernels(self) -> List[str]:
        """Return the names of the registered kernels, in the order they are tried."""
        return [entry.name for entry in self._entries]

    @contextmanager
    def override(
        self, impl: Callable, predicate: Optional[Callable] = None
    ) -> Generator[KernelHandle, None, None]:
        """
        Context manager registering a kernel with infinite priority for its duration (e.g., for
        tests and experiments). It is tried before every kernel of finite priority and every
        kernel of infinite priority registered before it.
        """
        handle = self.register(impl, predicate=predicate, priority=math.inf)
        try:
            yield handle
        finally:
            handle.remove()


def phase(name: str) -> Callable[[Callable], Phase]:
    """
    Decorator declaring a phase, with the decorated function as its default implementation. Used
    by DistConv's feature modules.

    Args:
        name (str): The phase name, e.g., "group_norm.stats".

    Returns:
        Callable[[Callable], Phase]: A decorator returning the ``Phase``.

    Raises:
        ValueError: If a phase with the name is already defined.
    """

    def decorator(default: Callable) -> Phase:
        if name in _PHASES:
            raise ValueError(f"DistConv: kernel phase {name!r} is already defined")
        _PHASES[name] = Phase(name, default)
        return _PHASES[name]

    return decorator


def get_phase(name: str) -> Phase:
    """
    Return the phase with the given name.

    Raises:
        ValueError: If no phase with the name is defined.
    """
    if name not in _PHASES:
        raise ValueError(
            f"DistConv: unknown kernel phase {name!r}; known phases: {phases()}"
        )
    return _PHASES[name]


def phases() -> List[str]:
    """Return the names of all defined phases."""
    return list(_PHASES)


@contextmanager
def default_kernels() -> Generator[None, None, None]:
    """Context manager ignoring all registered kernels for its duration."""
    global _defaults_only
    _defaults_only += 1
    try:
        yield
    finally:
        _defaults_only -= 1
