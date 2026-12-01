from math import prod
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.autograd import Function
from torch._subclasses.fake_tensor import is_fake
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.utils._pytree import tree_map

# Handlers for ops and functions that need distributed implementations, registered by feature
# modules (e.g., norm.py) so that they can depend on DCTensor without circular imports.
_DISPATCH_HANDLERS: Dict[Callable, Callable] = {}
_FUNCTION_HANDLERS: Dict[Callable, Callable] = {}


def register_dispatch(*ops: Callable) -> Callable:
    """
    Decorator registering a DCTensor __torch_dispatch__ handler for the given aten ops.

    The handler is called as handler(func, args, kwargs) and must return the op's result.
    """

    def decorator(handler: Callable) -> Callable:
        for op in ops:
            _DISPATCH_HANDLERS[op] = handler
        return handler

    return decorator


def register_function(*funcs: Callable) -> Callable:
    """
    Decorator registering a DCTensor __torch_function__ handler for the given torch functions.

    The handler is called as handler(func, types, args, kwargs) and may return NotImplemented to
    fall back to the default behavior.
    """

    def decorator(handler: Callable) -> Callable:
        for func in funcs:
            _FUNCTION_HANDLERS[func] = handler
        return handler

    return decorator


def infer_contiguous_format(tensor: torch.Tensor) -> torch.memory_format:
    """
    Infer the contiguous memory format for a tensor.

    Returns channels_last or channels_last_3d if the tensor is already in that format but otherwise
    defaults to contiguous_format. This is used for preserving the memory format through various
    communication operations (halo exchange and DCTensor redistribution).
    """
    if tensor.dim() == 4 and tensor.is_contiguous(memory_format=torch.channels_last):
        return torch.channels_last
    elif tensor.dim() == 5 and tensor.is_contiguous(
        memory_format=torch.channels_last_3d
    ):
        return torch.channels_last_3d
    return torch.contiguous_format


class ParallelStrategy:
    """
    ParallelStrategy defines the strategy for distributing tensors across multiple devices
    for parallel computation. It includes the number of shards, the dimension along which
    the tensor is sharded, and the device mesh configuration.
    """

    def __init__(
        self, num_shards: tuple, shard_dim: tuple = (2,), device_type: str = "cuda"
    ):
        """
        Initialize the ParallelStrategy.

        Args:
            num_shards (list): The number of shards to divide the tensor into.
            shard_dim (list, optional): The dimensions along which the tensor is sharded. Defaults to 2.
            device_type (str, optional): The device type to use with DeviceMesh. Defaults to "cuda".
        """
        self.num_shards = num_shards
        self.shard_dim = shard_dim
        self.total_num_shards = prod(self.num_shards)
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.ddp_ind = self.rank // self.total_num_shards

        self.ddp_ranks = self.world_size // self.total_num_shards
        # Convert linear rank to multi-dimensional shard indices (row-major order)
        self.shard_ind = []
        linear_idx = self.rank % self.total_num_shards
        stride = self.total_num_shards
        for num_shards_i in self.num_shards:
            stride //= num_shards_i
            self.shard_ind.append(linear_idx // stride)
            linear_idx %= stride

        self.distconv_dim_names = tuple([f"dc{i}" for i in self.shard_dim])
        mesh_shape = (self.ddp_ranks,) + self.num_shards
        mesh_dim_names = ("ddp",) + self.distconv_dim_names

        self.device_mesh = init_device_mesh(
            device_type,
            mesh_shape=mesh_shape,
            mesh_dim_names=mesh_dim_names,
        )

    def shard_to_rank(self, shard_ind):
        if isinstance(shard_ind, int):
            shard_ind = (shard_ind,)
        assert len(shard_ind) == len(self.num_shards)
        rank = 0
        stride = 1
        for shard_ind_dim_i, num_shards_dim_i in zip(
            reversed(shard_ind), reversed(self.num_shards)
        ):
            # modify shard ind for periodicity
            if shard_ind_dim_i < 0:
                shard_ind_dim_i = num_shards_dim_i - 1
            if shard_ind_dim_i == num_shards_dim_i:
                shard_ind_dim_i = 0
            rank += shard_ind_dim_i * stride
            stride *= num_shards_dim_i
        return rank + self.ddp_ind * self.total_num_shards

    def shard_groups(
        self, dim_indices: Optional[Iterable[int]] = None
    ) -> List[dist.ProcessGroup]:
        """
        Get the process groups for the given sharding dimensions, skipping dimensions that are
        not split.

        Args:
            dim_indices (Iterable[int], optional): Indices into shard_dim. Defaults to all
                sharding dimensions.

        Returns:
            List[dist.ProcessGroup]: The process group of each split sharding dimension.
        """
        if dim_indices is None:
            dim_indices = range(len(self.shard_dim))
        # Mesh dimension 0 is the DDP dimension
        return [
            self.device_mesh.get_group(i + 1)
            for i in dim_indices
            if self.num_shards[i] > 1
        ]

    @property
    def num_shards(self):
        return self._num_shards

    @num_shards.setter
    def num_shards(self, value):
        if isinstance(value, int):
            self._num_shards = (value,)
        elif isinstance(value, (tuple, list)):
            self._num_shards = tuple(value)
        else:
            raise TypeError(f"Unexpected num_shards type {type(value)}")
        self.total_num_shards = prod(self._num_shards)

    @property
    def shard_dim(self):
        return self._shard_dim

    @shard_dim.setter
    def shard_dim(self, value):
        if isinstance(value, int):
            self._shard_dim = (value,)
        elif isinstance(value, (tuple, list)):
            self._shard_dim = tuple(value)
        else:
            raise TypeError(f"Unexpected shard_dim type {type(value)}")
        # Validate each shard dimension is >= 2 (spatial dimensions only)
        for dim in self._shard_dim:
            if dim < 2:
                raise ValueError(
                    f"Invalid shard_dim value: {dim}. "
                    f"DistConv only supports sharding spatial dimensions (dim >= 2). "
                    f"Cannot shard batch dimension (0) or channel dimension (1)."
                )
        # Validate length matches num_shards if already set
        if hasattr(self, "_num_shards") and len(self._shard_dim) != len(
            self._num_shards
        ):
            raise ValueError(
                f"shard_dim length ({len(self._shard_dim)}) must match "
                f"num_shards length ({len(self._num_shards)})"
            )


def check_is_distconv_supported(
    tensor_shard_dim: int,
    tensor: torch.Tensor,
    weight: torch.Tensor,
    stride: List[int],
    padding: List[int],
    dilation: List[int],
    transpose: bool,
    output_padding: List[int],
    periodic_padding: Optional[int] = None,
) -> None:
    """
    Check if the distributed convolution is supported with the given parameters.

    DistConv exchanges a fixed halo of ``kernel_size // 2`` (odd kernels) or 0
    (even kernels) along the shard dimension. A configuration is supported only
    if each shard's output has the right size, lines up with the global output,
    and depends only on its local input plus that halo.

    Args:
        tensor_shard_dim (int): The dimension along which the tensor is sharded.
        tensor (torch.Tensor): The local input tensor.
        weight (torch.Tensor): The convolution kernel tensor.
        stride (List[int]): The stride of the convolution.
        padding (List[int]): The padding added to the input tensor. For periodic
            tensors this already accounts for the periodic padding.
        dilation (List[int]): The dilation applied to the kernel.
        transpose (bool): Whether the convolution is transposed.
        output_padding (List[int]): The output padding for transposed convolution.
        periodic_padding (Optional[int]): The circular padding applied along the
            shard dimension, or None if the tensor is not periodic.

    Raises:
        Exception: If dilation is not 1.
        Exception: If the local input is smaller than the halo.
        Exception: If input size is not divisible by stride (regular convolution).
        Exception: If kernel size is odd and padding is not equivalent to "same"
            (regular convolution).
        Exception: If kernel size is even and padding is not zero, or stride is
            not divisible by kernel size (regular convolution).
        Exception: If the local output size is not stride times the local input
            size (transposed convolution).
        Exception: If the halo does not cover the neighboring inputs the local
            outputs depend on (transposed convolution).
    """
    shard_dim = tensor_shard_dim - 2
    kernel_size = weight.size(tensor_shard_dim)
    s = stride[shard_dim]
    p = padding[shard_dim]
    if dilation[shard_dim] != 1:
        raise Exception("DistConv: dilation must be 1")

    input_size = tensor.size(tensor_shard_dim)
    halo_size = kernel_size // 2 if kernel_size % 2 == 1 else 0
    if input_size < halo_size:
        raise Exception(
            f"DistConv: the local input size along the shard dimension ({input_size}) "
            f"must be at least the halo size ({halo_size})"
        )

    if not transpose:
        # The halo replaces the padding, so output j reads the same inputs
        # locally as globally only when the padding equals the halo size.
        if input_size % s != 0:
            raise Exception("DistConv: input size must be divisible by stride")
        if kernel_size % 2 == 1:
            if (kernel_size // 2) != p:
                raise Exception(
                    'DistConv: when kernel size is odd, padding must be equivalent to "same"'
                )
        else:
            if p != 0:
                raise Exception(
                    "DistConv: when kernel size is even, padding must be zero"
                )
            if s % kernel_size != 0:
                raise Exception(
                    "DistConv: when kernel size is even, stride must be divisble by kernel size"
                )
        return

    output_size = (input_size - 1) * s - 2 * p + kernel_size + output_padding[shard_dim]
    if output_size != input_size * s:
        raise Exception(
            "DistConv: for transposed convolution, the local output size along the "
            "shard dimension must equal the stride times the local input size.\n"
            "This indicates incompatible kernel size, stride, padding, and/or output "
            "padding for the given input shape and parallel strategy."
        )

    # Input i contributes to outputs s*i + t - p for kernel taps t in [0, k).
    # The outputs owned by a shard need this many inputs from each neighbor.
    needed_left = (kernel_size - 1 - p) // s
    needed_right = (s - 1 + p) // s
    if max(needed_left, needed_right) > halo_size:
        raise Exception(
            f"DistConv: transposed convolution needs {needed_left} (left) and "
            f"{needed_right} (right) neighboring inputs along the shard dimension, "
            f"but the halo size is {halo_size}."
            + (
                " Even kernels must not be larger than the stride."
                if kernel_size % 2 == 0
                else ""
            )
        )
    # The local convolution is run with padding p + s * halo_size.
    if p + s * halo_size < 0:
        raise Exception(
            "DistConv: transposed convolution padding is too small for the "
            "periodic padding along the shard dimension"
        )
    # The periodic halo wraps indefinitely, but the reference only wraps
    # periodic_padding inputs. They agree only if no output reads past those.
    if (
        periodic_padding is not None
        and max(needed_left, needed_right) > periodic_padding
    ):
        raise Exception(
            f"DistConv: transposed convolution needs {max(needed_left, needed_right)} "
            "neighboring inputs along the shard dimension, but the periodic padding "
            f"is only {periodic_padding}"
        )


def _halo_wire_view(tensor: torch.Tensor) -> torch.Tensor:
    """Expose dense channels-last storage as a plain-contiguous P2P view."""
    memory_format = infer_contiguous_format(tensor)
    if memory_format == torch.channels_last:
        return tensor.permute(0, 2, 3, 1)
    if memory_format == torch.channels_last_3d:
        return tensor.permute(0, 2, 3, 4, 1)
    return tensor


@torch.library.custom_op("distconv::exchange_halos", mutates_args=())
def _exchange_halos(
    send_halo_minus: torch.Tensor,
    send_halo_plus: torch.Tensor,
    shard_ind: int,
    num_shards: int,
    minus_rank: int,
    plus_rank: int,
    is_periodic: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Abstract halo exchange method.

    Args:
        send_halo_minus (torch.Tensor): The input tensor halo to send to minus rank.
        send_halo_plus (torch.Tensor): The input tensor halo to send to plus rank.
        shard_ind (int): Index of the present shard (in the dimension used for this exchange).
        num_shards (int): Number of shards (in the dimension used for this exchange).
        minus_rank (int): Rank of the GPU in the minus direction for exchanging data.
        plus_rank (int): Rank of the GPU in the plus direction for exchanging data.
        is_periodic (bool): Is this dimension periodically padded?

    Returns:
        torch.Tensor: The tensor including the exchanged halos (minus).
        torch.Tensor: The tensor including the exchanged halos (plus).
    """
    halo_minus = torch.zeros_like(send_halo_minus)
    halo_plus = torch.zeros_like(send_halo_plus)
    if num_shards == 1:
        # Periodic faces wrap to the opposite local face. Avoid self-P2P and
        # keep outputs independent of inputs, as the custom-op schema requires.
        if is_periodic:
            halo_minus.copy_(send_halo_plus)
            halo_plus.copy_(send_halo_minus)
        return halo_minus, halo_plus

    # Gloo requires ordinary contiguous tensors, even when a tensor is dense
    # in channels-last order. Permuting its dimensions exposes that storage
    # without a copy and leaves the returned halo layout unchanged. Unusual
    # strides use packed buffers and copy the received values back after wait.
    send_minus_wire = _halo_wire_view(send_halo_minus).contiguous()
    send_plus_wire = _halo_wire_view(send_halo_plus).contiguous()
    recv_minus_view = _halo_wire_view(halo_minus)
    recv_plus_view = _halo_wire_view(halo_plus)
    recv_minus_wire = recv_minus_view.contiguous()
    recv_plus_wire = recv_plus_view.contiguous()
    ops = []
    if shard_ind > 0:
        # Receive halo from the previous rank and send their halo back
        ops += [
            dist.P2POp(dist.irecv, recv_minus_wire, minus_rank),
            dist.P2POp(
                dist.isend,
                send_minus_wire,
                minus_rank,
            ),
        ]
    if shard_ind < (num_shards - 1) or is_periodic:
        # Send halo to the next rank and receive their halo
        ops += [
            dist.P2POp(
                dist.isend,
                send_plus_wire,
                plus_rank,
            ),
            dist.P2POp(dist.irecv, recv_plus_wire, plus_rank),
        ]
    if shard_ind == 0 and is_periodic:
        ops += [
            dist.P2POp(dist.irecv, recv_minus_wire, minus_rank),
            dist.P2POp(
                dist.isend,
                send_minus_wire,
                minus_rank,
            ),
        ]

    # Execute communication operations
    if ops:
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()

    if recv_minus_wire is not recv_minus_view:
        recv_minus_view.copy_(recv_minus_wire)
    if recv_plus_wire is not recv_plus_view:
        recv_plus_view.copy_(recv_plus_wire)
    return halo_minus, halo_plus


@_exchange_halos.register_fake
def _exchange_halos_fake(
    send_halo_minus, send_halo_plus, shard_ind, num_shards,
    minus_rank, plus_rank, is_periodic,
):
    return torch.empty_like(send_halo_minus), torch.empty_like(send_halo_plus)


def forward_halo_exchange(
    tensor: torch.Tensor,
    halo_size: int,
    parallel_strategy: ParallelStrategy,
    dim_index: int,
    is_periodic: bool = False,
) -> torch.Tensor:
    """
    Perform forward halo exchange for distributed convolution.

    Args:
        tensor (torch.Tensor): The input tensor to exchange halos for.
        halo_size (int): The size of the halo to exchange.
        parallel_strategy (ParallelStrategy): The parallel strategy containing shard information.
        dim_index (int): Index into parallel_strategy.shard_dim specifying which
            sharding dimension to perform the halo exchange for.
        is_periodic (bool, optional): Whether to use periodic (circular) boundary
            conditions for this dimension. Defaults to False.

    Returns:
        torch.Tensor: The tensor including the exchanged halos.
    """
    # Check if halo exchange is needed
    if halo_size == 0:
        return tensor

    # Detect memory format to preserve throughout operations
    memory_format = infer_contiguous_format(tensor)

    # Extract parallel strategy parameters
    shard_dim = parallel_strategy.shard_dim[dim_index]
    num_shards = parallel_strategy.num_shards[dim_index]
    shard_ind = parallel_strategy.shard_ind[dim_index]

    # Prepare halos for sending and receiving
    inner_halo_minus = tensor.narrow(shard_dim, 0, halo_size)
    inner_halo_plus = tensor.narrow(shard_dim, -halo_size, halo_size)

    # Define communication operations
    shard_minus = list(parallel_strategy.shard_ind)
    shard_minus[dim_index] -= 1
    shard_plus = list(parallel_strategy.shard_ind)
    shard_plus[dim_index] += 1
    minus_rank = parallel_strategy.shard_to_rank(shard_minus)
    plus_rank = parallel_strategy.shard_to_rank(shard_plus)
    halo_minus, halo_plus = _exchange_halos(
        inner_halo_minus.contiguous(memory_format=memory_format),
        inner_halo_plus.contiguous(memory_format=memory_format),
        shard_ind, num_shards, minus_rank, plus_rank, is_periodic,
    )

    # Concatenate received halos with the original tensor
    tensor_with_halo = torch.cat([halo_minus, tensor, halo_plus], dim=shard_dim)

    return tensor_with_halo


def backward_halo_exchange(
    tensor: torch.Tensor,
    halo_size: int,
    parallel_strategy: ParallelStrategy,
    dim_index: int,
    is_periodic: bool = False,
) -> torch.Tensor:
    """
    Perform backward halo exchange for distributed convolution.

    Args:
        tensor (torch.Tensor): The input tensor to exchange halos for.
        halo_size (int): The size of the halo to exchange.
        parallel_strategy (ParallelStrategy): The parallel strategy containing shard information.
        dim_index (int): Index into parallel_strategy.shard_dim specifying which
            sharding dimension to perform the halo exchange for.
        is_periodic (bool, optional): Whether to use periodic (circular) boundary
            conditions for this dimension. Defaults to False.

    Returns:
        torch.Tensor: The tensor including halo contributions.
    """
    # Check if halo exchange is needed
    if halo_size == 0:
        return tensor

    # Detect memory format to preserve throughout operations
    memory_format = infer_contiguous_format(tensor)

    # Extract parallel strategy parameters
    shard_dim = parallel_strategy.shard_dim[dim_index]
    num_shards = parallel_strategy.num_shards[dim_index]
    shard_ind = parallel_strategy.shard_ind[dim_index]

    # Prepare halos for sending and receiving
    send_halo_minus = tensor.narrow(shard_dim, 0, halo_size)
    send_halo_plus = tensor.narrow(shard_dim, -halo_size, halo_size)

    # Define communication operations
    shard_minus = list(parallel_strategy.shard_ind)
    shard_minus[dim_index] -= 1
    shard_plus = list(parallel_strategy.shard_ind)
    shard_plus[dim_index] += 1
    minus_rank = parallel_strategy.shard_to_rank(shard_minus)
    plus_rank = parallel_strategy.shard_to_rank(shard_plus)
    recv_halo_minus, recv_halo_plus = _exchange_halos(
        send_halo_minus.contiguous(memory_format=memory_format),
        send_halo_plus.contiguous(memory_format=memory_format),
        shard_ind, num_shards, minus_rank, plus_rank, is_periodic,
    )

    # Accumulate received halos into the inner tensor
    inner_tensor = tensor.narrow(
        shard_dim, halo_size, tensor.size(shard_dim) - 2 * halo_size
    )
    inner_halo_minus = inner_tensor.narrow(shard_dim, 0, halo_size)
    inner_halo_plus = inner_tensor.narrow(shard_dim, -halo_size, halo_size)
    inner_halo_minus.add_(recv_halo_minus)
    inner_halo_plus.add_(recv_halo_plus)

    return inner_tensor


_CONVOLUTION_FRONTEND_OPS = {
    torch.ops.aten.conv1d.default,
    torch.ops.aten.conv2d.default,
    torch.ops.aten.conv3d.default,
    torch.ops.aten.conv1d.padding,
    torch.ops.aten.conv2d.padding,
    torch.ops.aten.conv3d.padding,
    torch.ops.aten._convolution_mode.default,
    torch.ops.aten.conv_transpose1d.default,
    torch.ops.aten.conv_transpose2d.input,
    torch.ops.aten.conv_transpose3d.input,
}


@register_dispatch(*_CONVOLUTION_FRONTEND_OPS)
def _distconv_convolution_frontend(func: Callable, args: Tuple, kwargs: Dict):
    # Inference mode exposes composite frontends before convolution.
    # Keep DCTensors wrapped so the decomposition still exchanges halos.
    return func.decompose(*args, **kwargs)


@register_dispatch(torch.ops.aten.convolution.default)
def distconv_forward(func: Callable, args: Tuple, kwargs: Dict) -> "DCTensor":
    """
    Perform the forward pass of the distributed convolution.

    Args:
        func (Callable): The convolution function to be applied.
        args (Tuple): The arguments to the convolution function.
        kwargs (Dict): The keyword arguments to the convolution function.

    Returns:
        DCTensor: The result of the convolution wrapped in a DCTensor.
    """
    # Convert args to a list for easier manipulation
    args = list(args)

    # Native decompositions can broadcast singleton spatial arguments. Expand
    # them before indexing shard axes, and copy lists before adjusting padding.
    ndims = args[1].dim() - 2
    for index in (3, 4, 5, 7):
        values = list(args[index])
        args[index] = values * ndims if len(values) == 1 else values

    # Unpack the necessary arguments
    tensor, weight, bias, stride, padding, dilation, transpose, output_padding = args[
        :8
    ]

    # Extract the parallel strategy and shard dimension from the input tensor
    parallel_strategy = tensor._parallel_strategy
    shard_dim = parallel_strategy.shard_dim
    is_periodic = tensor._is_periodic
    for i, shard_dim_i in enumerate(shard_dim):
        if is_periodic[i]:
            if transpose:
                padding[shard_dim_i - 2] -= (
                    stride[shard_dim_i - 2] * tensor._periodic_shard_padding[i]
                )
            else:
                assert padding[shard_dim_i - 2] == 0, (
                    "Cannot zero-pad a tensor marked for periodic padding on the shard dimension"
                )
                padding[shard_dim_i - 2] = tensor._periodic_shard_padding[i]

    # check for convNd_weight during double backprop
    if (
        isinstance(weight, DCTensor)
        and weight.shape[shard_dim[0]] * dilation[shard_dim[0] - 2]
        == tensor.shape[shard_dim[0]]
    ):
        args[0] = args[0].to_replicate()
        args[1] = args[1].to_replicate()

        # Materialize the deferred circular padding at the global boundaries.
        if any(is_periodic):
            circular_pad = [0] * (2 * ndims)
            for i, dim in enumerate(shard_dim):
                if is_periodic[i]:
                    pad_index = 2 * (tensor.ndim - 1 - dim)
                    width = tensor._periodic_shard_padding[i]
                    circular_pad[pad_index : pad_index + 2] = [width, width]
                    padding[dim - 2] = 0
            args[0] = torch.nn.functional.pad(args[0], circular_pad, mode="circular")

        # Note: DDP already scales the gradients by the world size
        grad_reduction_factor = parallel_strategy.ddp_ranks
        grad_reduction_factor = dist.get_world_size() / grad_reduction_factor

        grad_w = DCTensor(func(*args, **kwargs), tensor._parallel_strategy)
        return grad_w / grad_reduction_factor

    # Unwrap the underlying tensor from the DCTensor
    torch_tensor = tensor._tensor

    # Check if the distributed convolution is supported with the given parameters
    tensor_with_halo = torch_tensor
    halo_sizes = []
    cache_halos = not is_fake(torch_tensor)
    for i, shard_dim_i in enumerate(shard_dim):
        check_is_distconv_supported(
            shard_dim_i,
            torch_tensor,
            weight,
            stride,
            padding,
            dilation,
            transpose,
            output_padding,
            tensor._periodic_shard_padding[i] if is_periodic[i] else None,
        )

        # Determine the halo size for halo exchange
        kernel_size = weight.size(shard_dim_i)
        halo_size = kernel_size // 2 if (kernel_size % 2 == 1) else 0
        halo_sizes.append(halo_size)

        # Perform forward halo exchange to prepare the tensor for convolution
        tensor_with_halo = forward_halo_exchange(
            tensor_with_halo, halo_size, parallel_strategy, i, is_periodic[i]
        )

        # Keep the flattened structure fixed during tracing. Existing halo
        # tensors are preserved; uncached compiled inputs recompute in backward.
        if cache_halos:
            tensor._tensor_with_halo = tensor_with_halo

        if transpose:
            padding[shard_dim_i - 2] += stride[shard_dim_i - 2] * halo_size
        else:
            padding[shard_dim_i - 2] = 0
        # Update the arguments with the tensor including halos and adjusted padding
        args[0] = tensor_with_halo
        args[4] = padding
        args[7] = output_padding

    if cache_halos:
        tensor._tensor = tensor_with_halo
        for i, shard_dim_i in enumerate(shard_dim):
            tensor._tensor = tensor._tensor.narrow(
                shard_dim_i, halo_sizes[i], tensor.size(shard_dim_i)
            )
    # Perform the convolution operation
    out_tensor = func(*args, **kwargs)

    # Wrap the output tensor in a DCTensor and return it
    return DCTensor(out_tensor, parallel_strategy)


@register_dispatch(torch.ops.aten.convolution_backward.default)
def distconv_backward(
    func: Callable, args: Tuple, kwargs: Dict
) -> Tuple["DCTensor", torch.Tensor, torch.Tensor]:
    """
    Perform the backward pass of the distributed convolution.

    Args:
        func (Callable): The convolution function to be applied.
        args (Tuple): The arguments to the convolution function.
        kwargs (Dict): The keyword arguments to the convolution function.

    Returns:
        Tuple[DCTensor, torch.Tensor, torch.Tensor]: The gradients with respect to the input tensor, weight, and bias.
    """
    # Convert args to a list for easier manipulation
    args = list(args)

    # Autograd saves the original spatial arguments, so backward must expand
    # singleton lists independently of the forward normalization.
    ndims = args[2].dim() - 2
    for index in (4, 5, 6, 8):
        values = list(args[index])
        args[index] = values * ndims if len(values) == 1 else values

    # Unpack the necessary arguments
    (
        grad_out_tensor,
        input_tensor,
        weight,
        bias_size,
        stride,
        padding,
        dilation,
        transpose,
        output_padding,
    ) = args[:9]

    # Extract the parallel strategy and shard dimension from the gradient output tensor
    parallel_strategy = grad_out_tensor._parallel_strategy
    shard_dim = parallel_strategy.shard_dim
    is_periodic = input_tensor._is_periodic
    for i, shard_dim_i in enumerate(shard_dim):
        if is_periodic[i]:
            if transpose:
                padding[shard_dim_i - 2] -= (
                    stride[shard_dim_i - 2] * input_tensor._periodic_shard_padding[i]
                )
            else:
                assert padding[shard_dim_i - 2] == 0, (
                    "Cannot zero-pad a tensor marked for periodic padding on the shard dimension"
                )
                padding[shard_dim_i - 2] = input_tensor._periodic_shard_padding[i]

    # Unwrap the underlying tensors from the DCTensors
    grad_out_tensor = grad_out_tensor._tensor
    input_torch_tensor = input_tensor._tensor

    # Check if the distributed convolution is supported with the given parameters
    halo_sizes = []
    for i, shard_dim_i in enumerate(shard_dim):
        # Determine the halo size for halo exchange
        kernel_size = weight.size(shard_dim_i)
        halo_size = kernel_size // 2 if (kernel_size % 2 == 1) else 0
        halo_sizes.append(halo_size)
        check_is_distconv_supported(
            shard_dim_i,
            input_torch_tensor,
            weight,
            stride,
            padding,
            dilation,
            transpose,
            output_padding,
            input_tensor._periodic_shard_padding[i] if is_periodic[i] else None,
        )
        if transpose:
            padding[shard_dim_i - 2] += stride[shard_dim_i - 2] * halo_size
        else:
            padding[shard_dim_i - 2] = 0

    # Get the input tensor including halos if available, otherwise perform forward halo exchange
    if input_tensor._tensor_with_halo is not None:
        input_tensor_with_halo = input_tensor._tensor_with_halo
    else:
        input_tensor_with_halo = input_torch_tensor
        for i, shard_dim_i in enumerate(shard_dim):
            input_tensor_with_halo = forward_halo_exchange(
                input_tensor_with_halo,
                halo_sizes[i],
                parallel_strategy,
                i,
                is_periodic[i],
            )

    # Update the arguments with the gradient output tensor, input tensor including halos, and adjusted padding
    args[0] = grad_out_tensor
    args[1] = input_tensor_with_halo
    args[5] = padding
    args[8] = output_padding

    # Perform the backward convolution operation
    grad_in_tensor, grad_weight, grad_bias = func(*args, **kwargs)

    if grad_in_tensor is not None:
        for i, shard_dim_i in enumerate(shard_dim):
            # Perform backward halo exchange to accumulate halo contributions into the gradient input tensor
            grad_in_tensor = backward_halo_exchange(
                grad_in_tensor, halo_sizes[i], parallel_strategy, i, is_periodic[i]
            )

        # Wrap the gradient input tensor in a DCTensor
        grad_in_tensor = DCTensor(grad_in_tensor, parallel_strategy)
        # Double backward convolves its incoming gradient using the same
        # deferred padding as the original convolution input.
        grad_in_tensor._is_periodic = is_periodic
        grad_in_tensor._periodic_shard_padding = input_tensor._periodic_shard_padding

    # Return the gradients with respect to the input tensor, weight, and bias
    return grad_in_tensor, grad_weight, grad_bias


@register_dispatch(torch.ops.aten.transpose.int, torch.ops.aten.clone.default)
def _distconv_preserve_padding(func: Callable, args: Tuple, kwargs: Dict) -> "DCTensor":
    tensor = args[0]
    result = DCTensor(func(tensor._tensor, *args[1:], **kwargs), tensor._parallel_strategy)
    # The double-backward weight convolution swaps batch and channel axes.
    # Deferred padding remains valid when the shard axes stay in place.
    if func != torch.ops.aten.transpose.int or all(
        dim % tensor.ndim not in tensor._parallel_strategy.shard_dim for dim in args[1:]
    ):
        result._is_periodic = tensor._is_periodic
        result._periodic_shard_padding = tensor._periodic_shard_padding
    return result


class _StrategyReference:
    """Keep runtime resources shared when Dynamo deep-copies flatten metadata."""

    def __init__(self, strategy):
        self.strategy = strategy

    def __deepcopy__(self, memo):
        return self

    def __eq__(self, other):
        return isinstance(other, _StrategyReference) and self.strategy is other.strategy


class DCTensor(torch.Tensor):
    """
    A subclass of torch.Tensor used for representing spatially sharded tensors.
    """

    _tensor: torch.Tensor
    _tensor_with_halo: torch.Tensor = None
    _parallel_strategy: ParallelStrategy
    _is_periodic: Tuple[bool, ...] = ()
    _periodic_shard_padding: Tuple[int, ...] = ()

    @staticmethod
    def __new__(
        cls, tensor: torch.Tensor, parallel_strategy: ParallelStrategy
    ) -> "DCTensor":
        """
        Create a new DCTensor instance.

        Args:
            tensor (torch.Tensor): The underlying tensor.
            parallel_strategy (ParallelStrategy): The parallel strategy for distributing the tensor.

        Returns:
            DCTensor: A new instance of DCTensor.
        """
        dc_tensor = torch.Tensor._make_wrapper_subclass(
            cls,
            tensor.size(),
            strides=tensor.stride(),
            storage_offset=tensor.storage_offset(),
            dtype=tensor.dtype,
            layout=tensor.layout,
            device=tensor.device,
            requires_grad=tensor.requires_grad,
        )
        dc_tensor._tensor = tensor
        dc_tensor._parallel_strategy = parallel_strategy
        num_shard_dims = len(parallel_strategy.shard_dim)
        dc_tensor._is_periodic = tuple(False for _ in range(num_shard_dims))
        dc_tensor._periodic_shard_padding = tuple(0 for _ in range(num_shard_dims))

        return dc_tensor

    def __tensor_flatten__(self):
        """Flatten local data and the halo cache when it contains a tensor."""
        # Guard a snapshot of the configuration while sharing runtime resources.
        names = ["_tensor"]
        if self._tensor_with_halo is not None:
            names.append("_tensor_with_halo")
        return names, (
            _StrategyReference(self._parallel_strategy),
            (self._parallel_strategy.num_shards, self._parallel_strategy.shard_dim),
            self._is_periodic,
            self._periodic_shard_padding,
        )

    @staticmethod
    def __tensor_unflatten__(inner_tensors, flatten_spec, outer_size, outer_stride):
        """Restore the halo from inner tensors without recreating mesh resources."""
        strategy_ref, _, periodic, padding = flatten_spec
        strategy = strategy_ref.strategy
        tensor = inner_tensors["_tensor"]
        result = torch.Tensor._make_wrapper_subclass(
            DCTensor,
            tensor.size() if outer_size is None else outer_size,
            strides=tensor.stride() if outer_stride is None else outer_stride,
            storage_offset=tensor.storage_offset(),
            dtype=tensor.dtype,
            layout=tensor.layout,
            device=tensor.device,
            requires_grad=tensor.requires_grad,
        )
        result._tensor = tensor
        result._parallel_strategy = strategy
        result._is_periodic = periodic
        result._periodic_shard_padding = padding
        result._tensor_with_halo = inner_tensors.get("_tensor_with_halo")
        return result

    @classmethod
    def from_shard(
        cls, tensor: torch.Tensor, parallel_strategy: ParallelStrategy
    ) -> "DCTensor":
        """
        Create a DCTensor from a sharded tensor.

        Args:
            tensor (torch.Tensor): The sharded tensor.
            parallel_strategy (ParallelStrategy): The parallel strategy for distributing the tensor.

        Returns:
            DCTensor: A new instance of DCTensor.
        """
        return _FromTensor.apply(tensor, parallel_strategy)

    @classmethod
    def distribute(
        cls, tensor: torch.Tensor, parallel_strategy: ParallelStrategy
    ) -> "DCTensor":
        """
        Shard a tensor according to the given parallel strategy.

        Args:
            tensor (torch.Tensor): The tensor to be sharded.
            parallel_strategy (ParallelStrategy): The parallel strategy for sharding the tensor.

        Returns:
            DCTensor: A new instance of DCTensor with the tensor sharded according to the parallel strategy.
        """
        # Preserve memory format through distribution
        memory_format = infer_contiguous_format(tensor)
        placements = [Shard(i) for i in parallel_strategy.shard_dim]
        device_mesh = parallel_strategy.device_mesh[
            parallel_strategy.distconv_dim_names
        ]
        dtensor = distribute_tensor(
            tensor,
            device_mesh=device_mesh,
            placements=placements,
        )
        local_tensor = dtensor.to_local()
        # DTensor may not preserve memory format, so convert back if needed
        if memory_format != torch.contiguous_format:
            local_tensor = local_tensor.contiguous(memory_format=memory_format)
        return cls(local_tensor, parallel_strategy)

    def to_ddp(self) -> torch.Tensor:
        """
        Convert the DCTensor to a simple distributed data parallel tensor, resharding as necessary.

        Returns:
            torch.Tensor: The tensor resharded to the batch dimension.
        """
        # Preserve memory format through redistribution
        memory_format = infer_contiguous_format(self._tensor)
        device_mesh = self._parallel_strategy.device_mesh[
            self._parallel_strategy.distconv_dim_names
        ]
        placements = [Shard(i) for i in self._parallel_strategy.shard_dim]
        dtensor = DTensor.from_local(
            _ToTensor.apply(self),
            device_mesh=device_mesh,
            placements=placements,
        ).redistribute(
            device_mesh=device_mesh, placements=[Shard(0)] * device_mesh.ndim
        )
        local_tensor = dtensor.to_local()
        # DTensor may not preserve memory format, so convert back if needed
        if memory_format != torch.contiguous_format:
            local_tensor = local_tensor.contiguous(memory_format=memory_format)
        return local_tensor

    def to_replicate(self) -> torch.Tensor:
        """
        Convert the DCTensor to a simple replicated tensor.

        Returns:
            torch.Tensor: The full tensor.
        """
        # Preserve memory format through redistribution
        memory_format = infer_contiguous_format(self._tensor)
        device_mesh = self._parallel_strategy.device_mesh[
            self._parallel_strategy.distconv_dim_names
        ]
        placements = [Shard(i) for i in self._parallel_strategy.shard_dim]
        dtensor = DTensor.from_local(
            _ToTensor.apply(self),
            device_mesh=device_mesh,
            placements=placements,
        ).redistribute(
            device_mesh=device_mesh, placements=[Replicate()] * device_mesh.ndim
        )
        local_tensor = dtensor.to_local()
        # DTensor may not preserve memory format, so convert back if needed
        if memory_format != torch.contiguous_format:
            local_tensor = local_tensor.contiguous(memory_format=memory_format)
        return local_tensor

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        """
        Custom __torch_function__ implementation for DCTensor.
        Intercepts functions with handlers registered via register_function (e.g., circular
        padding).

        Args:
            func (Callable): The function to be dispatched.
            types (Tuple): The types of the arguments.
            args (Tuple, optional): The positional arguments for the function. Defaults to ().
            kwargs (Dict, optional): The keyword arguments for the function. Defaults to None.

        Returns:
            Any: The result of the dispatched function.
        """
        if kwargs is None:
            kwargs = {}

        # Use a registered handler if there is one
        handler = _FUNCTION_HANDLERS.get(func)
        if handler is not None:
            result = handler(func, types, args, kwargs)
            if result is not NotImplemented:
                return result

        # Dispatch determines output types; Tensor.__torch_function__ would convert every tensor
        # output to a DCTensor without its attributes, including outputs that are intentionally
        # plain (e.g., replicated norm statistics and ordinary parameter gradients).
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        """
        Custom __torch_dispatch__ implementation for DCTensor.
        Intercepts ops with handlers registered via register_dispatch (e.g., convolution).
        For other ops, applies the parent class implementation.

        Args:
            func (Callable): The function to be dispatched.
            types (Tuple): The types of the arguments.
            args (Tuple, optional): The positional arguments for the function. Defaults to ().
            kwargs (Dict, optional): The keyword arguments for the function. Defaults to None.

        Returns:
            Any: The result of the dispatched function.
        """
        if kwargs is None:
            kwargs = {}

        # Use a registered handler if there is one
        handler = _DISPATCH_HANDLERS.get(func)
        if handler is not None:
            return handler(func, args, kwargs)

        def unwrap(t):
            if isinstance(t, DCTensor):
                assert self._parallel_strategy == t._parallel_strategy, (
                    "Parallel strategy mismatch"
                )
                return t._tensor
            else:
                return t

        def wrap(t):
            if isinstance(t, torch.Tensor) and not isinstance(t, DCTensor):
                return DCTensor(t, self._parallel_strategy)
            else:
                return t

        return tree_map(wrap, func(*tree_map(unwrap, args), **tree_map(unwrap, kwargs)))

    def __repr__(self) -> str:
        """
        Return a string representation of the DCTensor.

        Returns:
            str: A string representation of the DCTensor.
        """
        return super().__repr__(tensor_contents=f"{self._tensor}")


def local_tensor(tensor):
    """Unwrap a DCTensor to its local tensor, passing anything else through."""
    return tensor._tensor if isinstance(tensor, DCTensor) else tensor


class _FromTensor(Function):
    """
    Convert a torch.Tensor to a DCTensor.

    Args:
        tensor (torch.Tensor): The input tensor to be converted.
        parallel_strategy (ParallelStrategy): The parallel strategy for distributing the tensor.

    Returns:
        DCTensor: The converted DCTensor.
    """

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, parallel_strategy: ParallelStrategy):
        ctx.parallel_strategy = parallel_strategy
        return DCTensor(tensor, parallel_strategy)

    @staticmethod
    def backward(ctx, grad: DCTensor):
        if not isinstance(grad, DCTensor):
            grad = DCTensor.from_shard(grad, ctx.parallel_strategy)
        return _ToTensor.apply(grad), None


class _ToTensor(Function):
    """
    Convert a DCTensor back to a torch.Tensor.

    Args:
        dc_tensor (DCTensor): The DCTensor to be converted.

    Returns:
        torch.Tensor: The converted torch.Tensor.
    """

    @staticmethod
    def forward(ctx, dc_tensor: DCTensor):
        ctx.parallel_strategy = dc_tensor._parallel_strategy
        ctx._is_periodic = dc_tensor._is_periodic
        ctx._periodic_shard_padding = dc_tensor._periodic_shard_padding
        # Need to alias the tensor to prevent the returned inner tensor from
        # creating circular references when its grad_fn gets modified
        return torch.Tensor(dc_tensor._tensor)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        result = _FromTensor.apply(grad, ctx.parallel_strategy)
        result._is_periodic = ctx._is_periodic
        result._periodic_shard_padding = ctx._periodic_shard_padding
        return result


# Dynamo may inline F.pad and reach the underlying C entry point
@register_function(torch.nn.functional.pad, torch._C._nn.pad)
def distconv_circular_pad(
    func: Callable, types: Tuple, args: Tuple, kwargs: Dict
) -> "DCTensor":
    """
    Handle circular padding for DCTensor by applying normal padding to non-shard dimensions
    and marking the shard dimension for circular handling during conv operations. Other padding
    modes fall back to the default behavior.

    Args:
        func (Callable): The F.pad function.
        types (Tuple): The types of the arguments.
        args (Tuple): The arguments to F.pad.
        kwargs (Dict): The keyword arguments to F.pad.

    Returns:
        DCTensor: The padded tensor with shard dimension marked for circular handling.
    """
    input_tensor = args[0] if args else None
    mode = args[2] if len(args) > 2 else kwargs.get("mode", "constant")
    if not (isinstance(input_tensor, DCTensor) and mode == "circular"):
        return NotImplemented

    pad = args[1] if len(args) > 1 else kwargs.get("pad")

    parallel_strategy = input_tensor._parallel_strategy
    shard_dim = parallel_strategy.shard_dim
    pad_list = list(pad)
    shard_padding = [
        0,
    ] * len(shard_dim)
    is_periodic = [
        False,
    ] * len(shard_dim)

    # Calculate padding indices for shard dimension
    ndim = input_tensor.dim()
    for i, shard_dim_i in enumerate(shard_dim):
        shard_pad_start_idx = 2 * (ndim - 1 - shard_dim_i)
        shard_pad_end_idx = shard_pad_start_idx + 1

        # Extract and store shard dimension padding
        if len(pad_list) > shard_pad_end_idx:
            shard_pad_minus = pad_list[shard_pad_start_idx]
            shard_pad_plus = pad_list[shard_pad_end_idx]

            assert shard_pad_minus == shard_pad_plus, (
                "Periodic padding must be symmetric on sharded dimension"
            )
            shard_padding[i] = shard_pad_minus
            is_periodic[i] = True

            # Disable padding on shard dimension for F.pad
            pad_list[shard_pad_start_idx] = 0
            pad_list[shard_pad_end_idx] = 0
        else:
            shard_padding[i] = 0
            is_periodic[i] = False

    # Call F.pad with modified padding (shard dim padding disabled)
    new_args = (_ToTensor.apply(input_tensor), tuple(pad_list)) + args[2:]
    partial_padded_tensor = func(*new_args, **kwargs)

    # Create result DCTensor with periodic flag and stored shard padding
    result: DCTensor = _FromTensor.apply(partial_padded_tensor, parallel_strategy)
    result._is_periodic = tuple(is_periodic)
    result._periodic_shard_padding = tuple(shard_padding)

    return result
