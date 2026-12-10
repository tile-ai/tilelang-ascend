# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
# cython: language_level=3

import torch
cimport cython
import ctypes
from collections import OrderedDict
from libc.stdint cimport int64_t, uintptr_t
from libc.stdlib cimport malloc, free
from tvm import tir
from tvm.tir import stmt_functor
from tvm.arith import Analyzer
from tilelang.utils.tensor import map_torch_type

cdef class CythonKernelWrapper:
    # Class attributes to store kernel configuration and library reference
    cdef:
        object dynamic_symbolic_map  # Maps dynamic dimensions to their corresponding tensor indices
        object buffer_device_map     # Maps buffer variables to their corresponding devices
        object buffer_dtype_map     # Maps buffer variables to their corresponding dtypes
        object static_shape_map     # Maps buffer variables to their corresponding static shapes
        object ptr_map              # Maps pointer arguments to their corresponding buffer indices
        list result_idx             # Indices of output tensors in the params list
        list workspace_idx          # Indices of workspace in the params list
        list auto_gm_idx            # Indices of auto-allocated GM workspace
        list params                 # List of parameter specifications (includes both inputs and outputs)
        object lib                  # Reference to the compiled library containing the kernel
        # Add new cache attributes
        list param_dtypes    # Cache for parameter dtypes
        list param_shapes    # Cache for parameter shapes as native Python lists
        object get_current_device
    # Exposed read-only for introspection/testing
    cdef readonly object shape_cache  # LRU cache for resolved output shapes, keyed by symbolic values
    cdef readonly int shape_cache_capacity  # Maximum number of entries kept in shape_cache
    def __cinit__(self, result_idx, workspace_idx, auto_gm_idx, params, lib):
        # Initialize wrapper with kernel configuration
        self.result_idx = result_idx
        self.workspace_idx = workspace_idx
        self.auto_gm_idx = auto_gm_idx
        self.params = params
        self.lib = lib
        # Convert TVM types to native Python types during initialization
        self.param_dtypes = [param.dtype for param in params]
        # Convert TVM shape arrays to native Python lists
        self.param_shapes = []
        self.get_current_device = torch.npu.current_device
        self.shape_cache = OrderedDict()
        self.shape_cache_capacity = 8192
        for param in params:
            native_shape = []
            for dim in param.shape:
                if isinstance(dim, tir.IntImm):
                    native_shape.append(int(dim))
                elif isinstance(dim, tir.Var):
                    native_shape.append(dim)  # Keep tir.Var for dynamic dimensions
                else:
                    native_shape.append(dim)
            self.param_shapes.append(native_shape)

    def set_dynamic_symbolic_map(self, dynamic_symbolic_map):
        self.dynamic_symbolic_map = dynamic_symbolic_map
        return self

    def set_buffer_dtype_map(self, buffer_dtype_map):
        self.buffer_dtype_map = buffer_dtype_map
        return self

    def set_static_shape_map(self, static_shape_map):
        self.static_shape_map = static_shape_map
        return self

    def set_ptr_map(self, ptr_map):
        self.ptr_map = ptr_map
        return self

    def set_buffer_device_map(self, buffer_device_map):
        self.buffer_device_map = buffer_device_map
        return self

    cpdef forward(self, list inputs, int64_t stream = -1):
        # Validate input dimensions and prepare for kernel execution
        cdef int total_params = len(self.params)
        cdef int total_inputs = len(inputs)
        cdef int total_result_idx = len(self.result_idx)
        cdef int total_workspace_idx = len(self.workspace_idx)
        cdef int total_auto_gm_idx = len(self.auto_gm_idx)
        cdef int total_dynamic_symbolics = len(self.dynamic_symbolic_map)

        # Ensure the number of inputs matches expected parameter count

        if stream == -1: 
            if torch.npu.is_available():
                stream = torch.npu.current_stream().npu_stream
            else:
                stream = 0

        cdef int ins_idx = 0
        cdef list tensor_list = []

        # Resolve symbolic values from input shapes (native torch ops, no TVM FFI)
        sym_vals = []
        for _, (ref_tensor_idx, ref_shape_idx) in self.dynamic_symbolic_map.items():
            sym_vals.append(int(inputs[ref_tensor_idx].shape[ref_shape_idx]))
        cache_key = tuple(sym_vals)

        # Cache resolved output/workspace shapes keyed by the symbolic values so
        # that repeated calls with identical shapes skip the TVM FFI shape resolution entirely
        cached_shapes = self.shape_cache.get(cache_key)
        cdef bint cache_miss = cached_shapes is None
        if not cache_miss:
            try:
                self.shape_cache.move_to_end(cache_key)
            except KeyError:
                pass
        else:
            # Constructed lazily in the tir.PrimExpr branch below; static-shape
            # kernels must not pay the TVM Analyzer construction cost even once.
            analyzer = None
            sym_val_by_name = {}
            for key, val in zip(self.dynamic_symbolic_map.keys(), sym_vals):
                sym_val_by_name[str(key)] = val
            cached_shapes = {}

        # Prepare input and output tensors
        for i in range(len(self.params)):
            if i in self.result_idx or i in self.workspace_idx:
                dtype = self.param_dtypes[i]
                if cache_miss:
                    shape = []
                    # Now working with native Python list, no FFI calls needed
                    for s in self.param_shapes[i]:
                        res = -1
                        if isinstance(s, int):
                            res = s
                        elif isinstance(s, tir.IntImm):
                            res = int(s.value)
                        elif isinstance(s, tir.PrimExpr):
                            vmap = {}
                            for v in tir.analysis.undefined_vars(s):
                                if str(v) not in sym_val_by_name:
                                    raise KeyError(f"Unfounded symbolic var: {str(v)}")
                                vmap[v] = tir.IntImm(v.dtype, sym_val_by_name[str(v)])
                            ss = stmt_functor.substitute(s, vmap)
                            if analyzer is None:
                                analyzer = Analyzer()
                            ss = analyzer.simplify(ss)
                            if isinstance(ss, tir.IntImm):
                                res = int(ss.value)
                            else:
                                raise ValueError(f"Shape not constant: {str(s)}")
                        else:
                            raise TypeError(f"Unsupported shape dim type: {type(s)} ({str(s)})")
                        shape.append(res)
                    cached_shapes[i] = shape
                else:
                    shape = cached_shapes[i]
                device = inputs[0].device if len(inputs) > 0 else torch.npu.current_device()
                tensor = torch.empty(*shape, dtype=dtype, device=device)
            elif i in self.auto_gm_idx:
                dtype = self.param_dtypes[i]
                shape = []
                # Auto GM: Dynamic shape scenarios are not supported currently  
                for dim_name in self.param_shapes[i]:
                    shape.append(dim_name)
                device = inputs[0].device if len(inputs) > 0 else torch.npu.current_device()
                tensor = torch.empty(*shape, dtype=dtype, device=device)
            else:
                tensor = inputs[ins_idx]
                ins_idx += 1
            tensor_list.append(tensor)

        # Store the successfully resolved shapes only after all buffers resolved,
        # so a failed resolution does not leave a partial cache entry behind
        if cache_miss:
            if len(self.shape_cache) >= self.shape_cache_capacity:
                self.shape_cache.popitem(last=False)
            self.shape_cache[cache_key] = cached_shapes

        # Convert tensor pointers to C void pointers for kernel call
        call_args = []
        for i in range(len(tensor_list)):
            tensor = tensor_list[i]
            if isinstance(tensor, torch.Tensor):
                if not tensor.is_contiguous():
                    raise ValueError(f"Input tensor at index {i} must be contiguous")
                call_args.append(ctypes.c_void_p(tensor.data_ptr()))
            elif isinstance(tensor, int):
                # Dynamic symbolics which are passed as integer arguments
                if i in self.ptr_map:
                    call_args.append(ctypes.c_void_p(tensor))
                else:
                    call_args.append(tensor)
            elif isinstance(tensor, float):
                call_args.append(ctypes.c_float(tensor))
            elif isinstance(tensor, bool):
                call_args.append(ctypes.c_bool(tensor))
            else:
                raise ValueError(f"Unsupported tensor type: {type(tensor)}")

        # Check buffer device
        # cdef str tensor_list_device_type = tensor_list[0].device.type
        if isinstance(tensor_list[0], torch.Tensor):
            tensor_list_device_type = tensor_list[0].device.type
        for param, (buffer_idx, device) in self.buffer_device_map.items():
            if isinstance(tensor_list[buffer_idx], torch.Tensor):
                tensor_device = tensor_list[buffer_idx].device
                # Compare device types and indices separately to handle both string and torch.device objects            
                if (tensor_list_device_type != device.type or 
                    (tensor_device.index is not None and device.index is not None and tensor_device.index != device.index)):
                    raise ValueError(f"Buffer device mismatch for parameter {param}: expected {device}, got {tensor_device}")

        # Check buffer dtype map
        for param, (buffer_idx, torch_dtype) in self.buffer_dtype_map.items():
            if isinstance(tensor_list[buffer_idx], torch.Tensor):
                if tensor_list[buffer_idx].dtype != torch_dtype:
                    raise ValueError(f"Buffer dtype mismatch for parameter {param}: expected {torch_dtype}, got {tensor_list[buffer_idx].dtype}")
        
        # Check static shape map
        #for param, (buffer_idx, shape_list) in self.static_shape_map.items():
        #    if isinstance(tensor_list[buffer_idx], torch.Tensor):
        #        for shape_idx, shape in shape_list:
        #            if tensor_list[buffer_idx].shape[shape_idx] != shape:
        #                raise ValueError(f"Static shape mismatch for parameter {param}: expected {shape} at index {shape_idx}, got {tensor_list[buffer_idx].shape}")

        # Add dynamic dimension values to kernel arguments
        for _, (buffer_idx, shape_idx) in self.dynamic_symbolic_map.items():
            call_args.append(ctypes.c_int64(inputs[buffer_idx].shape[shape_idx]))

        # Add npu stream to kernel arguments
        call_args.append(ctypes.c_void_p(stream))

        # Execute the kernel
        self.lib.call(*call_args)

        # Return output tensor(s)
        if len(self.result_idx) == 1:
            return tensor_list[self.result_idx[0]]
        else:
            return [tensor_list[i] for i in self.result_idx]
    