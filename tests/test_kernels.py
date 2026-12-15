"""Tests for custom kernels registered for the local phases of distributed ops."""

from collections import Counter
from copy import deepcopy
from typing import Optional, Sequence

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch._inductor.compile_fx import compile_fx, compile_fx_inner
from utils import cleanup_parallel_strategy, fp32_allclose

from distconv import DCTensor, ParallelStrategy, kernels
from distconv.distconv import infer_contiguous_format
from distconv.norm import (
    group_norm_apply,
    group_norm_backward,
    group_norm_backward_apply,
    group_norm_backward_sums,
    group_norm_forward,
    group_norm_stats,
)

PHASES = [
    group_norm_stats,
    group_norm_apply,
    group_norm_backward_sums,
    group_norm_backward_apply,
]


@pytest.fixture(scope="module")
def parallel_strategy(device: torch.device):
    ps = ParallelStrategy(num_shards=dist.get_world_size(), device_type=device.type)
    yield ps
    cleanup_parallel_strategy(ps)


@pytest.fixture(autouse=True)
def no_leaked_kernels():
    yield
    for phase in PHASES:
        assert phase.kernels() == []


def make_input(device, memory_format=torch.contiguous_format):
    x = torch.randn(2, 8, 16, 8, 4, device=device) * 3 + 1
    return x.contiguous(memory_format=memory_format)


def run_group_norm(norm: nn.Module, x: torch.Tensor, parallel_strategy, seed: int = 0):
    """Forward and backward of a group norm on a DCTensor; returns the local results."""
    norm.zero_grad(set_to_none=True)
    dcx = DCTensor.distribute(x, parallel_strategy).requires_grad_()
    dcy = norm(dcx)
    torch.manual_seed(seed)
    grad = torch.randn_like(dcy._tensor)
    dcy.backward(DCTensor.from_shard(grad, parallel_strategy))
    return (
        dcy._tensor.detach(),
        dcx.grad._tensor,
        norm.weight.grad.clone(),
        norm.bias.grad.clone(),
    )


def counting(phase: kernels.Phase, counts: Counter):
    """A kernel that counts its calls and delegates to the default."""

    def impl(*args, **kwargs):
        counts[phase] += 1
        return phase.default(*args, **kwargs)

    return impl


def assert_equal(actual, expected):
    for a, e in zip(actual, expected):
        assert torch.equal(a, e)


def test_override_invoked_and_bitwise_equal(parallel_strategy, device):
    norm = nn.GroupNorm(2, 8).to(device)
    x = make_input(device)
    with kernels.default_kernels():
        expected = run_group_norm(norm, x, parallel_strategy)

    counts = Counter()
    handles = [p.register(counting(p, counts)) for p in PHASES]
    try:
        actual = run_group_norm(norm, x, parallel_strategy)
    finally:
        for handle in handles:
            handle.remove()
    assert counts == Counter({p: 1 for p in PHASES})
    assert_equal(actual, expected)


def test_predicate_decline_uses_default(parallel_strategy, device):
    def never(*args, **kwargs):
        raise AssertionError("declined kernel called")

    norm = nn.GroupNorm(2, 8).to(device)
    x = make_input(device)
    expected = run_group_norm(norm, x, parallel_strategy)
    seen = []

    def predicate(*args, **kwargs):
        seen.append(args[0].shape)
        return False

    handles = [p.register(never, predicate=predicate) for p in PHASES]
    try:
        actual = run_group_norm(norm, x, parallel_strategy)
    finally:
        for handle in handles:
            handle.remove()
    assert len(seen) == len(PHASES)
    assert_equal(actual, expected)


@pytest.mark.parametrize(
    "memory_format", [torch.contiguous_format, torch.channels_last_3d]
)
def test_providers_coexist_by_predicate(parallel_strategy, device, memory_format):
    """One provider serves channels-last inputs and another contiguous ones."""

    def input_of(p, args):
        # The backward phases take grad_out first and the input second
        return args[1] if p in (group_norm_backward_sums, group_norm_backward_apply) else args[0]

    def is_channels_last(p):
        return lambda *args: input_of(p, args).is_contiguous(
            memory_format=torch.channels_last_3d
        )

    def is_contiguous(p):
        return lambda *args: input_of(p, args).is_contiguous()

    cl_counts, contig_counts = Counter(), Counter()
    handles = []
    for p in PHASES:
        handles.append(
            p.register(counting(p, cl_counts), predicate=is_channels_last(p), name="cl")
        )
        handles.append(
            p.register(
                counting(p, contig_counts), predicate=is_contiguous(p), name="contig"
            )
        )
    try:
        run_group_norm(
            nn.GroupNorm(2, 8).to(device),
            make_input(device, memory_format),
            parallel_strategy,
        )
    finally:
        for handle in handles:
            handle.remove()
    served, idle = (
        (cl_counts, contig_counts)
        if memory_format == torch.channels_last_3d
        else (contig_counts, cl_counts)
    )
    assert served == Counter({p: 1 for p in PHASES})
    assert not idle


def test_selection_order(device):
    phase = group_norm_stats
    x = torch.randn(2, 4, 8, device=device)

    def a(*args):
        pass

    def b(*args):
        pass

    def c(*args):
        pass

    ha = phase.register(a, priority=1, name="a")
    hb = phase.register(b, name="b")
    try:
        # Higher priority wins regardless of registration order
        assert phase.select(x, 2) is a
        assert phase.kernels() == ["a", "b"]
        # Among equal priorities, the most recent registration wins
        hc = phase.register(c, priority=1, name="c")
        assert phase.select(x, 2) is c
        hc.remove()
        assert phase.select(x, 2) is a

        # Scoped overrides take precedence and are removed on exit
        with phase.override(c):
            assert phase.select(x, 2) is c
            with kernels.default_kernels():
                assert phase.select(x, 2) is phase.default
            assert phase.select(x, 2) is c
        assert phase.select(x, 2) is a
    finally:
        ha.remove()
        hb.remove()
    hb.remove()  # Removing twice has no effect
    assert phase.select(x, 2) is phase.default


def test_override_and_infinite_priority(device):
    phase = group_norm_stats
    x = torch.randn(2, 4, 8, device=device)

    def a(*args):
        pass

    def b(*args):
        pass

    with phase.override(a):
        # A later kernel of infinite priority is tried first, as documented
        hb = phase.register(b, priority=float("inf"))
        try:
            assert phase.select(x, 2) is b
        finally:
            hb.remove()
        assert phase.select(x, 2) is a


def test_nan_priority_rejected():
    with pytest.raises(ValueError, match="NaN"):
        group_norm_stats.register(lambda *args: None, priority=float("nan"))
    assert group_norm_stats.kernels() == []


def test_predicate_removing_its_kernel(device):
    """A one-shot kernel that removes itself during selection does not skip the next kernel."""
    phase = group_norm_stats
    x = torch.randn(2, 4, 8, device=device)

    def b(*args):
        pass

    def c(*args):
        pass

    def remove_self(*args):
        ha.remove()
        return False

    hc = phase.register(c, name="c")
    hb = phase.register(b, name="b")
    ha = phase.register(lambda *args: None, predicate=remove_self, name="a")
    try:
        assert phase.kernels() == ["a", "b", "c"]
        assert phase.select(x, 2) is b
        assert phase.kernels() == ["b", "c"]
    finally:
        for handle in (ha, hb, hc):
            handle.remove()


def test_decorator_and_phase_lookup(device):
    assert kernels.get_phase("group_norm.stats") is group_norm_stats
    assert "group_norm.stats" in kernels.phases()
    with pytest.raises(ValueError):
        kernels.get_phase("group_norm.nonexistent")
    with pytest.raises(ValueError):

        @kernels.phase("group_norm.stats")
        def duplicate(*args):
            pass

    # A phase has its default's docstring, which documents the phase's contract
    assert group_norm_stats.__doc__ == group_norm_stats.default.__doc__

    @group_norm_stats.register(name="decorated")
    def decorated(*args):
        pass

    try:
        assert callable(decorated)
        assert group_norm_stats.kernels() == ["decorated"]
    finally:
        # A decorator registration has no handle; clear it for the leak check
        group_norm_stats._entries.clear()


# An independent implementation of the forward phases, for mixing with the default backward phases
# and vice versa


def float64_stats(x: torch.Tensor, num_groups: int):
    xg = x.unflatten(1, (num_groups, -1)).flatten(2).double()
    mean = xg.mean(-1)
    var = (xg - mean.unsqueeze(-1)).square().mean(-1)
    return mean.float(), var.float()


def float64_apply(x, mean, var, eps, weight, bias, activation, out_dtype):
    N, C = x.shape[:2]
    G = mean.size(1)
    stat_shape = (N, G) + (1,) * (x.dim() - 1)
    rstd = torch.rsqrt(var.double() + eps)
    xg = x.unflatten(1, (G, C // G)).double()
    y = ((xg - mean.double().view(stat_shape)) * rstd.view(stat_shape)).flatten(1, 2)
    shape = (1, C) + (1,) * (x.dim() - 2)
    if weight is not None:
        y = y * weight.double().view(shape)
    if bias is not None:
        y = y + bias.double().view(shape)
    if activation == "relu":
        y = y.clamp_min(0)
    y = y.to(out_dtype).contiguous(memory_format=infer_contiguous_format(x))
    return y, rstd.float()


def _double(t):
    return None if t is None else t.double()


def float64_backward_sums(grad_out, x, mean, rstd, weight, bias, activation):
    means = group_norm_backward_sums.default(
        *map(_double, (grad_out, x, mean, rstd, weight, bias)), activation
    )
    return tuple(m.float() for m in means)


def float64_backward_apply(
    grad_out,
    x,
    mean,
    rstd,
    weight,
    bias,
    mean_dxhat,
    mean_dxhat_xhat,
    activation,
    output_mask,
):
    dx, dw, db = group_norm_backward_apply.default(
        *map(
            _double,
            (grad_out, x, mean, rstd, weight, bias, mean_dxhat, mean_dxhat_xhat),
        ),
        activation,
        output_mask,
    )
    if dx is not None:
        dx = dx.to(x.dtype).contiguous(memory_format=infer_contiguous_format(x))
    acc = torch.promote_types(x.dtype, torch.float32)
    if dw is not None:
        dw = dw.to(acc)
    if db is not None:
        db = db.to(acc)
    return dx, dw, db


FLOAT64_KERNELS = {
    group_norm_stats: float64_stats,
    group_norm_apply: float64_apply,
    group_norm_backward_sums: float64_backward_sums,
    group_norm_backward_apply: float64_backward_apply,
}


@pytest.mark.parametrize("custom_phases", [PHASES[:2], PHASES[2:], PHASES[::2]])
def test_mixed_providers(
    parallel_strategy, device, custom_phases: Sequence[kernels.Phase]
):
    """Kernels for some phases and the defaults for the others give the same results."""
    norm = nn.GroupNorm(2, 8).to(device)
    x = make_input(device)
    expected = run_group_norm(norm, x, parallel_strategy)
    handles = [p.register(FLOAT64_KERNELS[p]) for p in custom_phases]
    try:
        actual = run_group_norm(norm, x, parallel_strategy)
    finally:
        for handle in handles:
            handle.remove()
    for a, e in zip(actual, expected):
        assert fp32_allclose(a, e)


@pytest.mark.parametrize("custom", [False, True])
def test_fused_relu(parallel_strategy, device, custom: bool):
    """The activation argument of the phases, which the aten handlers do not use."""
    norm = nn.GroupNorm(2, 8).to(device)
    nn.init.normal_(norm.weight)
    nn.init.normal_(norm.bias)
    x = make_input(device).requires_grad_()
    ref_y = F.relu(norm(x))
    grad_y = torch.randn_like(ref_y)
    ref_y.backward(grad_y)

    rank = dist.get_rank()
    world = dist.get_world_size()
    local_x = x.detach().chunk(world, dim=2)[rank]
    local_grad = grad_y.chunk(world, dim=2)[rank]
    groups = parallel_strategy.shard_groups()
    handles = [p.register(FLOAT64_KERNELS[p]) for p in PHASES] if custom else []
    try:
        y, mean, rstd = group_norm_forward(
            local_x, norm.weight, norm.bias, 2, norm.eps, groups, activation="relu"
        )
        grad_in, grad_weight, grad_bias = group_norm_backward(
            local_grad,
            local_x,
            mean,
            rstd,
            norm.weight,
            2,
            [True, True, True],
            groups,
            bias=norm.bias,
            activation="relu",
        )
    finally:
        for handle in handles:
            handle.remove()
    dist.all_reduce(grad_weight)
    dist.all_reduce(grad_bias)
    assert fp32_allclose(y, ref_y.detach().chunk(world, dim=2)[rank])
    assert fp32_allclose(grad_in, x.grad.chunk(world, dim=2)[rank])
    assert fp32_allclose(grad_weight, norm.weight.grad)
    assert fp32_allclose(grad_bias.to(norm.bias.dtype), norm.bias.grad)


# A compile-safe custom kernel: the default phases wrapped in custom ops with fake implementations

_compiled_calls = Counter()


@torch.library.custom_op("distconv_test_registry::gn_stats", mutates_args=())
def _op_stats(x: torch.Tensor, num_groups: int) -> tuple[torch.Tensor, torch.Tensor]:
    _compiled_calls["stats"] += 1
    return group_norm_stats.default(x, num_groups)


@_op_stats.register_fake
def _(x, num_groups):
    stat = x.new_empty(
        (x.size(0), num_groups), dtype=torch.promote_types(x.dtype, torch.float32)
    )
    return stat, torch.empty_like(stat)


@torch.library.custom_op("distconv_test_registry::gn_apply", mutates_args=())
def _op_apply(
    x: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    eps: float,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    activation: Optional[str],
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    _compiled_calls["apply"] += 1
    return group_norm_apply.default(
        x, mean, var, eps, weight, bias, activation, out_dtype
    )


@_op_apply.register_fake
def _(x, mean, var, eps, weight, bias, activation, out_dtype):
    out = torch.empty_like(x, dtype=out_dtype)
    return out, torch.empty_like(var)


@pytest.fixture
def parallel_strategy_unsharded(device: torch.device):
    ps = ParallelStrategy(num_shards=1, device_type=device.type)
    yield ps
    cleanup_parallel_strategy(ps)


def test_compile_with_custom_kernel(parallel_strategy_unsharded, device):
    """
    Custom kernels that are custom ops run inside a compiled graph. Unsharded, since compiling
    the cross-shard reduction of group norm statistics is not yet supported (independently of
    custom kernels).
    """
    parallel_strategy = parallel_strategy_unsharded
    torch._dynamo.reset()
    torch.manual_seed(123)
    norm = nn.GroupNorm(2, 8).to(device)
    # Inductor, recording the ops of the graphs it compiles (after AOT autograd, so below the
    # DCTensor handlers)
    graph_ops = set()

    def inner_compile(gm, example_inputs, **kwargs):
        graph_ops.update(n.target for n in gm.graph.nodes if n.op == "call_function")
        return compile_fx_inner(gm, example_inputs, **kwargs)

    def backend(gm, example_inputs):
        return compile_fx(gm, example_inputs, inner_compile=inner_compile)

    compiled = torch.compile(deepcopy(norm), backend=backend, fullgraph=True)
    x = make_input(device)
    expected = run_group_norm(norm, x, parallel_strategy)

    _compiled_calls.clear()
    handles = [
        group_norm_stats.register(_op_stats),
        group_norm_apply.register(_op_apply),
    ]
    try:
        for _ in range(2):
            actual = run_group_norm(compiled, x, parallel_strategy)
            for a, e in zip(actual, expected):
                assert fp32_allclose(a, e)
    finally:
        for handle in handles:
            handle.remove()
        torch._dynamo.reset()
    # The custom kernels are ops of the compiled graph, and ran on every call
    assert torch.ops.distconv_test_registry.gn_stats.default in graph_ops
    assert torch.ops.distconv_test_registry.gn_apply.default in graph_ops
    assert _compiled_calls == Counter(stats=2, apply=2)


def test_unsharded_phases_run_back_to_back(device):
    """Unsharded, the statistics and reductions pass from one phase to the next unchanged."""
    passed = {}

    def stats(x, num_groups):
        passed["stats"] = group_norm_stats.default(x, num_groups)
        return passed["stats"]

    def apply(x, mean, var, *args):
        assert mean is passed["stats"][0] and var is passed["stats"][1]
        return group_norm_apply.default(x, mean, var, *args)

    def backward_sums(*args):
        passed["backward_sums"] = group_norm_backward_sums.default(*args)
        return passed["backward_sums"]

    def backward_apply(grad_out, x, mean, rstd, weight, bias, m1, m2, *args):
        assert m1 is passed["backward_sums"][0] and m2 is passed["backward_sums"][1]
        return group_norm_backward_apply.default(
            grad_out, x, mean, rstd, weight, bias, m1, m2, *args
        )

    x = make_input(device).detach()
    weight = torch.randn(8, device=device)
    impls = (stats, apply, backward_sums, backward_apply)
    handles = [p.register(impl) for p, impl in zip(PHASES, impls)]
    try:
        y, mean, rstd = group_norm_forward(x, weight, None, 2, 1e-5, [])
        grads = group_norm_backward(
            torch.randn_like(y), x, mean, rstd, weight, 2, [True, True, True], []
        )
    finally:
        for handle in handles:
            handle.remove()
    assert mean is passed["stats"][0]
    assert all(g is not None for g in grads[:2])


@pytest.mark.parametrize(
    "shape,memory_format",
    [
        ((2, 8, 16, 8, 4), torch.contiguous_format),
        ((2, 8, 16, 8, 4), torch.channels_last_3d),
        ((2, 8, 16, 8), torch.contiguous_format),
        ((2, 8, 16, 8), torch.channels_last),
    ],
)
def test_default_phases_keep_memory_format(
    parallel_strategy: ParallelStrategy, device: torch.device, shape, memory_format
):
    # The handlers rely on the phases returning the output and input gradient in the input's
    # memory format
    x = torch.randn(shape, device=device).contiguous(memory_format=memory_format)
    weight = torch.randn(8, device=device)
    groups = parallel_strategy.shard_groups()
    y, mean, rstd = group_norm_forward(x, weight, None, 2, 1e-5, groups)
    grad_in, _, _ = group_norm_backward(
        torch.randn_like(y), x, mean, rstd, weight, 2, [True, True, True], groups
    )
    assert y.is_contiguous(memory_format=memory_format)
    assert grad_in.is_contiguous(memory_format=memory_format)


def test_channels_not_divisible_by_groups(device: torch.device):
    # Called directly, without aten.group_norm's check; a custom stats kernel that skips the
    # check must not reach the cross-shard merge with a wrong element count
    x = torch.randn(2, 6, 4, 4, 4, device=device)
    handle = group_norm_stats.register(
        lambda x, g: (x.new_zeros(x.size(0), g), x.new_ones(x.size(0), g))
    )
    try:
        with pytest.raises(RuntimeError, match="divisible by num_groups"):
            group_norm_forward(x, None, None, 4, 1e-5, [])
    finally:
        handle.remove()


def test_parameter_gradients_in_accumulation_dtype(device: torch.device):
    # The local partial parameter gradients are in the accumulation dtype for reduced-precision
    # parameters (autograd casts them to the parameter dtype)
    x = make_input(device).to(torch.bfloat16)
    weight = torch.randn(8, device=device, dtype=torch.bfloat16)
    bias = torch.randn(8, device=device, dtype=torch.bfloat16)
    y, mean, rstd = group_norm_forward(x, weight, bias, 2, 1e-5, [])
    _, grad_weight, grad_bias = group_norm_backward(
        torch.randn_like(y), x, mean, rstd, weight, 2, [True, True, True], [], bias=bias
    )
    assert grad_weight.dtype == torch.float32
    assert grad_bias.dtype == torch.float32


def test_backward_sums_in_accumulation_dtype(device: torch.device):
    # A weight wider than the accumulation dtype does not widen the reductions
    x = make_input(device)
    weight = torch.randn(8, device=device, dtype=torch.float64)
    mean, var = group_norm_stats(x, 2)
    _, rstd = group_norm_apply(x, mean, var, 1e-5, weight, None, None, x.dtype)
    sums = group_norm_backward_sums(torch.randn_like(x), x, mean, rstd, weight, None, None)
    assert all(s.dtype == torch.float32 for s in sums)
