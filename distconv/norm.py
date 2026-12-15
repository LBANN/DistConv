"""
Distributed normalization (group and instance norm) for DCTensor. Layer norm is supported only
over unsharded dimensions, where it is local to each shard.

Group normalization is split into local phases (statistics and normalization in the forward
pass, gradient reductions and the gradients in the backward pass), with the statistics and
reductions combined across shards in between. The default implementations of the phases in the
first section operate on local (unwrapped) tensors, and custom kernels may be registered for each
of them (see distconv.kernels). The second section combines the phases with communication: ``groups`` is a list
of process groups, one per sharded dimension being normalized over; statistics are combined across
each group in turn. Since the combination is associative, reducing one mesh dimension at a time is
exact. The third section registers the DCTensor handlers that invoke these functions.

Precision: the output and input gradient have the input dtype, and the parameter gradients have
the parameter dtype, as in native PyTorch (group_norm_backward returns the local partial parameter
gradients in at least float32, and autograd casts them to the parameter dtype). The computation
and the statistics saved for the backward pass are in at least float32 for any combination of
dtypes, on every device. Native PyTorch rounds the saved statistics to a reduced-precision input
dtype in some cases (depending on the op, device, and affine parameters), which corrupts the
gradients when the variance is small relative to the mean, so results are at least as accurate as
native and may differ from it within reduced-precision tolerance. Native PyTorch also rejects some
mixed-dtype combinations that are supported here.
"""

import inspect
from math import prod
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .distconv import (
    DCTensor,
    infer_contiguous_format,
    local_tensor,
    register_dispatch,
    register_function,
)
from . import kernels
from .utils import signature_from_schema


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Accumulation dtype for statistics (at least fp32)."""
    return torch.promote_types(dtype, torch.float32)


def _merge_var_mean(
    mean: torch.Tensor,
    var: torch.Tensor,
    local_count: int,
    groups: List[dist.ProcessGroup],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Combine local means and biased variances over ``local_count`` elements each across the shards
    of all ``groups``. Within each group, the per-shard (count, mean, M2) statistics are combined
    with the parallel variance algorithm of Chan et al., which avoids the cancellation of a
    sum/sum-of-squares reduction. An empty shard contributes nothing (its statistics are NaN).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The global mean and biased variance.
    """
    count = torch.full_like(mean, local_count)
    m2 = var * local_count
    for group in groups:
        stats = torch.stack([count, mean, m2])
        gathered = [torch.empty_like(stats) for _ in range(dist.get_world_size(group))]
        dist.all_gather(gathered, stats, group=group)
        counts, means, m2s = torch.stack(gathered).unbind(1)

        # Empty shards have NaN statistics and must not contribute
        nonempty = counts > 0
        means = torch.where(nonempty, means, 0)
        m2s = torch.where(nonempty, m2s, 0)

        count = counts.sum(0)
        mean = (counts * means).sum(0) / count
        m2 = m2s.sum(0) + (counts * (means - mean).square()).sum(0)
    return mean, m2 / count


def _merge_means(
    means: Sequence[torch.Tensor], local_count: int, groups: List[dist.ProcessGroup]
) -> Tuple[torch.Tensor, ...]:
    """
    Combine local means over ``local_count`` elements each across the shards of all ``groups``,
    as sums weighted by the local counts, in a single all-reduce per group. An empty shard
    contributes nothing (its means are NaN).

    Returns:
        Tuple[torch.Tensor, ...]: The global means, in the order of ``means``.
    """
    if local_count > 0:
        sums = torch.stack(
            [m * local_count for m in means] + [torch.full_like(means[0], local_count)]
        )
    else:
        sums = means[0].new_zeros((len(means) + 1,) + means[0].shape)
    for group in groups:
        dist.all_reduce(sums, group=group)
    *totals, count = sums.unbind(0)
    return tuple(total / count for total in totals)


def _grouped(x: torch.Tensor, num_groups: int) -> torch.Tensor:
    """View ``x`` with the channels split into (num_groups, channels per group)."""
    return x.unflatten(1, (num_groups, x.size(1) // num_groups))


def _group_numel(x: torch.Tensor, num_groups: int) -> int:
    """Number of local elements in each group of ``x``."""
    return x.size(1) // num_groups * prod(x.shape[2:])


def _stat_view(stat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """View an (N, G) statistic so that it broadcasts against the grouped input."""
    return stat.view(stat.shape + (1,) * (x.dim() - 2))


def _grad_wrt_normalized(
    dyg: torch.Tensor,
    xhat: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    activation: Optional[str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return the gradient with respect to the affine output (gated by the activation) and with
    respect to the normalized input, both grouped and in the accumulation dtype.
    """
    num_groups, group_size = xhat.shape[1:3]
    weight_shape = (num_groups, group_size) + (1,) * (xhat.dim() - 3)
    if activation == "relu":
        pre = xhat
        if weight is not None:
            pre = pre * weight.view(weight_shape)
        if bias is not None:
            pre = pre + bias.view(weight_shape)
        # Spelled as in threshold_backward, which passes the gradient of a NaN input
        dyg = torch.where(pre <= 0, 0, dyg)
    elif activation is not None:
        raise ValueError(f"DistConv: unsupported group norm activation {activation!r}")
    dxhat = dyg if weight is None else dyg * weight.view(weight_shape)
    return dyg, dxhat


# Local phases of group normalization, declared with their default implementations. Custom kernels
# may be registered for each phase with its register method (see distconv.kernels). Statistics are
# (N, G) in the accumulation dtype (at least float32), and are means over the elements of each group
# (NaN for an empty shard), so that no phase needs the element count; DistConv converts them to
# sums only to combine them across shards. Tensor outputs have the input's memory format.


@kernels.phase("group_norm.stats")
def group_norm_stats(
    x: torch.Tensor, num_groups: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Local statistics of each group of ``x`` (the ``group_norm.stats`` phase).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The mean and the biased variance over the local
        elements of each group, (N, G) in the accumulation dtype. Both are NaN for an empty
        shard.
    """
    xg = _grouped(x, num_groups).to(_acc_dtype(x.dtype))
    var, mean = torch.var_mean(xg, dim=tuple(range(2, xg.dim())), correction=0)
    return mean, var


@kernels.phase("group_norm.apply")
def group_norm_apply(
    x: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    eps: float,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    activation: Optional[str],
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Normalize ``x`` with the given (global) mean and biased variance, apply the affine
    transformation and the activation (None or "relu"), and round to ``out_dtype`` (the
    ``group_norm.apply`` phase).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The output, in ``out_dtype`` and the input's memory
        format, and the reciprocal standard deviation ``rsqrt(var + eps)`` (N, G) in the
        accumulation dtype, which is saved for the backward pass.
    """
    C = x.size(1)
    rstd = torch.rsqrt(var + eps)
    xg = _grouped(x, mean.size(1))
    out = ((xg - _stat_view(mean, xg)) * _stat_view(rstd, xg)).flatten(1, 2)
    affine_shape = (1, C) + (1,) * (x.dim() - 2)
    if weight is not None:
        out = out * weight.view(affine_shape)
    if bias is not None:
        out = out + bias.view(affine_shape)
    if activation == "relu":
        out = torch.relu(out)
    elif activation is not None:
        raise ValueError(f"DistConv: unsupported group norm activation {activation!r}")
    out = out.to(out_dtype).contiguous(memory_format=infer_contiguous_format(x))
    return out, rstd


def _backward_terms(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    activation: Optional[str],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return the grouped rstd, normalized input ``xhat``, gradient with respect to the affine output
    (gated by the activation), and gradient ``dxhat`` with respect to the normalized input, in the
    accumulation dtype.
    """
    acc = _acc_dtype(x.dtype)
    xg = _grouped(x, mean.size(1)).to(acc)
    dyg = _grouped(grad_out, mean.size(1)).to(acc)
    rstd = _stat_view(rstd, xg).to(acc)
    xhat = (xg - _stat_view(mean, xg).to(acc)) * rstd
    dyg, dxhat = _grad_wrt_normalized(dyg, xhat, weight, bias, activation)
    return rstd, xhat, dyg, dxhat


@kernels.phase("group_norm.backward_sums")
def group_norm_backward_sums(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    activation: Optional[str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Local reductions for the input gradient (the ``group_norm.backward_sums`` phase), where
    ``dxhat`` is the gradient with respect to the normalized input and ``xhat`` the normalized
    input. Called only if the input gradient is required. ``bias`` is needed only for the gate of
    the fused activation; aten's group norm backward does not receive it, so the aten handler
    passes None for both ``bias`` and ``activation``.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The means of ``dxhat`` and ``dxhat * xhat`` over the
        local elements of each group, (N, G) in the accumulation dtype. Both are NaN for an
        empty shard.
    """
    _, xhat, _, dxhat = _backward_terms(
        grad_out, x, mean, rstd, weight, bias, activation
    )
    dims = tuple(range(2, xhat.dim()))
    # dxhat has the weight dtype if it is wider than the accumulation dtype
    acc = _acc_dtype(x.dtype)
    return dxhat.mean(dim=dims).to(acc), (dxhat * xhat).mean(dim=dims).to(acc)


@kernels.phase("group_norm.backward_apply")
def group_norm_backward_apply(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    mean_dxhat: Optional[torch.Tensor],
    mean_dxhat_xhat: Optional[torch.Tensor],
    activation: Optional[str],
    output_mask: Sequence[bool],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Gradients with respect to the input and the affine parameters (the
    ``group_norm.backward_apply`` phase), given the global means of ``dxhat`` and
    ``dxhat * xhat`` over each group (None unless ``output_mask[0]``). As in
    ``group_norm.backward_sums``, ``bias`` is needed only for the gate of the fused activation and
    is None on the aten path.

    Returns:
        Tuple: The input gradient (input dtype and memory format; None unless
        ``output_mask[0]``), and the local partial weight gradient (None unless
        ``output_mask[1]`` and there is a weight) and bias gradient (None unless
        ``output_mask[2]``). Both are (C,) in the accumulation dtype (at least float32), as
        fused kernels accumulate them. The caller casts them to the parameter dtype; on the aten
        path autograd does so on each shard, before the gradients are reduced across shards.
    """
    rstd, xhat, dyg, dxhat = _backward_terms(
        grad_out, x, mean, rstd, weight, bias, activation
    )
    grad_in = grad_weight = grad_bias = None
    if output_mask[0]:
        assert mean_dxhat is not None and mean_dxhat_xhat is not None
        grad_in = rstd * (
            dxhat
            - (_stat_view(mean_dxhat, xhat) + xhat * _stat_view(mean_dxhat_xhat, xhat))
        )
        grad_in = (
            grad_in.flatten(1, 2)
            .to(x.dtype)
            .contiguous(memory_format=infer_contiguous_format(x))
        )
    param_dims = (0,) + tuple(range(3, xhat.dim()))
    if output_mask[1] and weight is not None:
        grad_weight = (dyg * xhat).sum(dim=param_dims).flatten()
    if output_mask[2]:
        grad_bias = dyg.sum(dim=param_dims).flatten()
    return grad_in, grad_weight, grad_bias


# Distributed group normalization, combining the local phases with communication. Nothing runs
# between the phases unless the input is sharded.


def group_norm_forward(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    num_groups: int,
    eps: float,
    groups: List[dist.ProcessGroup],
    activation: Optional[str] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Distributed equivalent of ``aten.native_group_norm``, with an optional fused activation. The
    computation and the returned statistics are in the accumulation dtype (at least fp32), and
    the output is in ``out_dtype`` (by default the input dtype).

    The statistics are saved for the backward pass, which reconstructs the normalized input from
    them. Unlike native group norm, they are never rounded to a reduced-precision input dtype,
    which badly corrupts the gradients when the variance is small relative to the mean (e.g., a
    bf16 mean of 1.0039 rounds to 1.0 while rstd is ~200), though the output is unaffected.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: The output, mean (N, G) and rstd (N, G).

    Raises:
        RuntimeError: If the number of channels is not divisible by ``num_groups``.
    """
    # aten.group_norm checks this, but a direct call to aten.native_group_norm reaches the handler
    # without the check, and a custom stats kernel need not make it
    if x.size(1) % num_groups != 0:
        raise RuntimeError(
            f"DistConv: expected the number of channels ({x.size(1)}) to be divisible by "
            f"num_groups ({num_groups})"
        )
    mean, var = group_norm_stats(x, num_groups)
    if groups:
        mean, var = _merge_var_mean(mean, var, _group_numel(x, num_groups), groups)
    out, rstd = group_norm_apply(
        x,
        mean,
        var,
        eps,
        weight,
        bias,
        activation,
        x.dtype if out_dtype is None else out_dtype,
    )
    return out, mean, rstd


def group_norm_backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: Optional[torch.Tensor],
    num_groups: int,
    output_mask: Sequence[bool],
    groups: List[dist.ProcessGroup],
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Distributed equivalent of ``aten.native_group_norm_backward``, with an optional fused
    activation (which requires the bias, if any). The weight and bias gradients are local partial
    sums, to be summed across shards by gradient reduction (e.g., DistConvDDP).
    """
    mean_dxhat = mean_dxhat_xhat = None
    if output_mask[0]:
        mean_dxhat, mean_dxhat_xhat = group_norm_backward_sums(
            grad_out, x, mean, rstd, weight, bias, activation
        )
        if groups:
            mean_dxhat, mean_dxhat_xhat = _merge_means(
                (mean_dxhat, mean_dxhat_xhat), _group_numel(x, num_groups), groups
            )
    return group_norm_backward_apply(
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
    )


# DCTensor handlers


@register_dispatch(torch.ops.aten.native_group_norm.default)
def distconv_group_norm_forward(
    func: Callable, args: Tuple, kwargs: Dict
) -> Tuple[DCTensor, torch.Tensor, torch.Tensor]:
    """
    Perform the forward pass of group normalization with statistics reduced across all shards.

    Args:
        func (Callable): The native group norm function (unused).
        args (Tuple): The arguments to the group norm function.
        kwargs (Dict): The keyword arguments to the group norm function.

    Returns:
        Tuple[DCTensor, torch.Tensor, torch.Tensor]: The output, mean, and rstd.
    """
    tensor, weight, bias, _, _, _, num_groups, eps = args
    parallel_strategy = tensor._parallel_strategy
    torch_tensor = tensor._tensor

    groups = parallel_strategy.shard_groups()
    out, mean, rstd = group_norm_forward(
        torch_tensor, weight, bias, num_groups, eps, groups
    )
    return DCTensor(out, parallel_strategy), mean, rstd


@register_dispatch(torch.ops.aten.native_group_norm_backward.default)
def distconv_group_norm_backward(
    func: Callable, args: Tuple, kwargs: Dict
) -> Tuple[DCTensor, torch.Tensor, torch.Tensor]:
    """
    Perform the backward pass of group normalization with statistics reduced across all shards.

    Args:
        func (Callable): The native group norm backward function (unused).
        args (Tuple): The arguments to the group norm backward function.
        kwargs (Dict): The keyword arguments to the group norm backward function.

    Returns:
        Tuple[DCTensor, torch.Tensor, torch.Tensor]: The gradients with respect to the input
        tensor, weight, and bias. The weight and bias gradients are local partial sums.
    """
    grad_out, tensor, mean, rstd, weight, _, _, _, num_groups, output_mask = args
    parallel_strategy = tensor._parallel_strategy
    torch_tensor = tensor._tensor

    groups = parallel_strategy.shard_groups()
    grad_in, grad_weight, grad_bias = group_norm_backward(
        local_tensor(grad_out),
        torch_tensor,
        mean,
        rstd,
        weight,
        num_groups,
        output_mask,
        groups,
    )
    if grad_in is not None:
        grad_in = DCTensor(grad_in, parallel_strategy)
    return grad_in, grad_weight, grad_bias


def _check_layer_norm_unsharded(tensor: DCTensor, normalized_shape: Sequence[int]):
    """
    Raise if any dimension normalized over by layer norm is sharded. Otherwise the statistics are
    local to each shard and the native op is exact.

    DCTensor does not track permutations, so after one the shard dimension may be stale. A
    sharded dimension permuted into the normalized dimensions is then still caught by the native
    op's shape validation, since normalized_shape gives its global size but the input has its
    local size.

    Raises:
        NotImplementedError: If a normalized dimension is sharded.
    """
    parallel_strategy = tensor._parallel_strategy
    ndim = tensor._tensor.dim()
    normalized_dims = range(max(ndim - len(normalized_shape), 0), ndim)
    sharded_dims = [
        dim
        for dim, num_shards in zip(
            parallel_strategy.shard_dim, parallel_strategy.num_shards
        )
        if num_shards > 1 and dim in normalized_dims
    ]
    if sharded_dims:
        raise NotImplementedError(
            f"DistConv: layer norm over sharded dimension(s) {sharded_dims} is not supported "
            "(only over unsharded dimensions, e.g., channels in a channels-last layout). To "
            "normalize over channels and spatial dimensions, use GroupNorm(1, C) instead (with a "
            "per-channel rather than elementwise affine; GroupNorm(1, C, affine=False) is "
            "equivalent to LayerNorm without one). If you need distributed layer norm, please "
            "open an issue at https://github.com/LBANN/DistConv/issues."
        )


@register_dispatch(torch.ops.aten.native_layer_norm.default)
def distconv_layer_norm_forward(
    func: Callable, args: Tuple, kwargs: Dict
) -> Tuple[DCTensor, torch.Tensor, torch.Tensor]:
    """
    Perform the forward pass of layer normalization over unsharded dimensions, which is local to
    each shard.

    Args:
        func (Callable): The native layer norm function.
        args (Tuple): The arguments to the layer norm function.
        kwargs (Dict): The keyword arguments to the layer norm function.

    Returns:
        Tuple[DCTensor, torch.Tensor, torch.Tensor]: The output, mean, and rstd.

    Raises:
        NotImplementedError: If a normalized dimension is sharded.
    """
    tensor, normalized_shape, weight, bias, eps = args
    _check_layer_norm_unsharded(tensor, normalized_shape)
    out, mean, rstd = func(tensor._tensor, normalized_shape, weight, bias, eps)
    return DCTensor(out, tensor._parallel_strategy), mean, rstd


@register_dispatch(torch.ops.aten.native_layer_norm_backward.default)
def distconv_layer_norm_backward(
    func: Callable, args: Tuple, kwargs: Dict
) -> Tuple[Optional[DCTensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Perform the backward pass of layer normalization over unsharded dimensions, which is local to
    each shard.

    Args:
        func (Callable): The native layer norm backward function.
        args (Tuple): The arguments to the layer norm backward function.
        kwargs (Dict): The keyword arguments to the layer norm backward function.

    Returns:
        Tuple[Optional[DCTensor], Optional[torch.Tensor], Optional[torch.Tensor]]: The gradients
        with respect to the input tensor, weight, and bias. The weight and bias gradients are
        local partial sums, to be summed across shards by gradient reduction (e.g., DistConvDDP).

    Raises:
        NotImplementedError: If a normalized dimension is sharded.
    """
    grad_out, tensor, normalized_shape, *rest = args
    _check_layer_norm_unsharded(tensor, normalized_shape)
    grad_in, grad_weight, grad_bias = func(
        local_tensor(grad_out), tensor._tensor, normalized_shape, *rest
    )
    if grad_in is not None:
        grad_in = DCTensor(grad_in, tensor._parallel_strategy)
    return grad_in, grad_weight, grad_bias


def _update_running_stat(
    running: torch.Tensor,
    batch_stat: torch.Tensor,
    momentum: float,
    nonempty: torch.Tensor,
):
    """
    Update a running statistic in place with a batch statistic, as in the native op. The update
    is computed in the dtype of the batch statistic (at least float32) and rounded to the running
    statistic's dtype once, as the native op does; rounding each term to a reduced-precision
    running statistic's dtype would compound the rounding errors.

    Args:
        running (torch.Tensor): The running statistic, updated in place.
        batch_stat (torch.Tensor): The batch statistic (at least float32).
        momentum (float): The weight of the batch statistic.
        nonempty (torch.Tensor): A boolean scalar tensor. If False (e.g., for a globally empty
            input, whose statistics are NaN), the running statistic is left unchanged. A tensor
            rather than a Python bool avoids host-device synchronization.
    """
    acc = torch.promote_types(running.dtype, batch_stat.dtype)
    updated = running.to(acc) * (1 - momentum) + batch_stat * momentum
    running.copy_(torch.where(nonempty, updated, running.to(acc)))


_INSTANCE_NORM_SIGNATURES = {
    F.instance_norm: inspect.signature(F.instance_norm),
    torch.instance_norm: signature_from_schema(torch.ops.aten.instance_norm.default),
}


@register_function(F.instance_norm, torch.instance_norm)
def distconv_instance_norm(
    func: Callable, types: Tuple, args: Tuple, kwargs: Dict
) -> DCTensor:
    """
    Perform instance normalization of a DCTensor as group normalization with one group per
    channel, which reduces statistics across shards (the native implementation dispatches to
    backend-specific batch norm ops). Normalizing with running statistics (use_input_stats=False)
    is purely local and falls back to the default behavior.

    Args:
        func (Callable): The F.instance_norm or torch.instance_norm function.
        types (Tuple): The types of the arguments.
        args (Tuple): The positional arguments to the function.
        kwargs (Dict): The keyword arguments to the function.

    Returns:
        DCTensor: The normalized tensor.
    """
    bound = _INSTANCE_NORM_SIGNATURES[func].bind(*args, **kwargs)
    bound.apply_defaults()
    input = bound.arguments["input"]
    if not (isinstance(input, DCTensor) and bound.arguments["use_input_stats"]):
        return NotImplemented
    weight, bias = bound.arguments["weight"], bound.arguments["bias"]
    running_mean = bound.arguments["running_mean"]
    running_var = bound.arguments["running_var"]
    momentum, eps = bound.arguments["momentum"], bound.arguments["eps"]

    # Call aten.native_group_norm rather than F.group_norm: under CUDA autocast, group_norm upcasts
    # its input to float32 (giving a float32 output), but instance norm keeps the input dtype, and
    # autocast does not affect native_group_norm.
    N, C = input.shape[:2]
    HxW = prod(input.shape[2:])
    out, mean, rstd = torch.native_group_norm(input, weight, bias, N, C, HxW, C, eps)

    # Update the running statistics with the batch-averaged instance statistics. As in the native
    # op, a globally empty spatial input (whose statistics are NaN) leaves them unchanged.
    if running_mean is not None or running_var is not None:
        with torch.no_grad():
            # Global spatial count, kept on the device (and created with a fill rather than a
            # host-to-device copy) to avoid synchronization
            count = torch.full((), HxW, dtype=torch.float64, device=input.device)
            for group in input._parallel_strategy.shard_groups():
                dist.all_reduce(count, group=group)
            nonempty = count > 0

            if running_mean is not None:
                _update_running_stat(running_mean, mean.mean(0), momentum, nonempty)
            if running_var is not None:
                var = rstd.double().pow(-2) - eps
                unbiased_var = var * count / (count - 1).clamp(min=1)
                _update_running_stat(
                    running_var, unbiased_var.mean(0), momentum, nonempty
                )

    return out
