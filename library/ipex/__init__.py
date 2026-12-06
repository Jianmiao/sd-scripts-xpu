import os
import sys
import torch
try:
    import intel_extension_for_pytorch as ipex # pylint: disable=import-error, unused-import
    has_ipex = True
except Exception:
    has_ipex = False
from .hijacks import ipex_hijacks

torch_version = float(torch.__version__[:3])

# pylint: disable=protected-access, missing-function-docstring, line-too-long

def ipex_init(): # pylint: disable=too-many-statements
    try:
        if hasattr(torch, "cuda") and hasattr(torch.cuda, "is_xpu_hijacked") and torch.cuda.is_xpu_hijacked:
            return True, "Skipping IPEX hijack"
        else:
            try:
                # force xpu device on torch compile and triton
                # import inductor utils to get around lazy import
                from torch._inductor import utils as torch_inductor_utils # pylint: disable=import-error, unused-import # noqa: F401
                torch._inductor.utils.GPU_TYPES = ["xpu"]
                torch._inductor.utils.get_gpu_type = lambda *args, **kwargs: "xpu"
                from triton import backends as triton_backends # pylint: disable=import-error
                triton_backends.backends["nvidia"].driver.is_active = lambda *args, **kwargs: False
            except Exception:
                pass
            # Replace cuda with xpu:
            try:
                torch.cuda.current_device = torch.xpu.current_device
            except Exception:
                pass
            try:
                torch.cuda.current_stream = torch.xpu.current_stream
            except Exception:
                pass
            try:
                torch.cuda.device = torch.xpu.device
            except Exception:
                pass
            try:
                torch.cuda.device_count = torch.xpu.device_count
            except Exception:
                pass
            try:
                torch.cuda.device_of = torch.xpu.device_of
            except Exception:
                pass
            try:
                torch.cuda.get_device_name = torch.xpu.get_device_name
            except Exception:
                pass
            try:
                torch.cuda.get_device_properties = torch.xpu.get_device_properties
            except Exception:
                pass
            try:
                torch.cuda.init = torch.xpu.init
            except Exception:
                pass
            try:
                torch.cuda.is_available = torch.xpu.is_available
            except Exception:
                pass
            try:
                torch.cuda.is_initialized = torch.xpu.is_initialized
            except Exception:
                pass
            try:
                torch.cuda.is_current_stream_capturing = lambda: False
            except Exception:
                pass
            try:
                torch.cuda.stream = torch.xpu.stream
            except Exception:
                pass
            try:
                torch.cuda.Event = torch.xpu.Event
            except Exception:
                pass
            try:
                torch.cuda.Stream = torch.xpu.Stream
            except Exception:
                pass
            try:
                torch.Tensor.cuda = torch.Tensor.xpu
            except Exception:
                pass
            try:
                torch.Tensor.is_cuda = torch.Tensor.is_xpu
            except Exception:
                pass
            try:
                torch.nn.Module.cuda = torch.nn.Module.xpu
            except Exception:
                pass
            # # torch.cuda.Optional = removed: no torch.xpu.Optional in 2.13
            try:
                torch.cuda.__cached__ = torch.xpu.__cached__
            except Exception:
                pass
            try:
                torch.cuda.__loader__ = torch.xpu.__loader__
            except Exception:
                pass
            try:
                torch.cuda.streams = torch.xpu.streams
            except Exception:
                pass
            try:
                torch.cuda.Any = torch.xpu.Any
            except Exception:
                pass
            try:
                torch.cuda.__doc__ = torch.xpu.__doc__
            except Exception:
                pass
            try:
                torch.cuda.default_generators = torch.xpu.default_generators
            except Exception:
                pass
            try:
                torch.cuda._get_device_index = torch.xpu._get_device_index
            except Exception:
                pass
            try:
                torch.cuda.__path__ = torch.xpu.__path__
            except Exception:
                pass
            try:
                torch.cuda.set_stream = torch.xpu.set_stream
            except Exception:
                pass
            try:
                torch.cuda.torch = torch.xpu.torch
            except Exception:
                pass
            # torch.cuda.Union = torch.xpu.Union
            try:
                torch.cuda.__annotations__ = torch.xpu.__annotations__
            except Exception:
                pass
            try:
                torch.cuda.__package__ = torch.xpu.__package__
            except Exception:
                pass
            try:
                torch.cuda.__builtins__ = torch.xpu.__builtins__
            except Exception:
                pass
            try:
                torch.cuda._lazy_init = torch.xpu._lazy_init
            except Exception:
                pass
            try:
                torch.cuda.StreamContext = torch.xpu.StreamContext
            except Exception:
                pass
            try:
                torch.cuda._lazy_call = torch.xpu._lazy_call
            except Exception:
                pass
            try:
                torch.cuda.random = torch.xpu.random
            except Exception:
                pass
            try:
                torch.cuda._device = torch.xpu._device
            except Exception:
                pass
            try:
                torch.cuda.__name__ = torch.xpu.__name__
            except Exception:
                pass
            try:
                torch.cuda._device_t = torch.xpu._device_t
            except Exception:
                pass
            try:
                torch.cuda.__spec__ = torch.xpu.__spec__
            except Exception:
                pass
            try:
                torch.cuda.__file__ = torch.xpu.__file__
            except Exception:
                pass
            # torch.cuda.is_current_stream_capturing = torch.xpu.is_current_stream_capturing

            if torch_version < 2.3:
                try:
                    torch.cuda._initialization_lock = torch.xpu.lazy_init._initialization_lock
                except Exception:
                    pass
                try:
                    torch.cuda._initialized = torch.xpu.lazy_init._initialized
                except Exception:
                    pass
                try:
                    torch.cuda._is_in_bad_fork = torch.xpu.lazy_init._is_in_bad_fork
                except Exception:
                    pass
                try:
                    torch.cuda._lazy_seed_tracker = torch.xpu.lazy_init._lazy_seed_tracker
                except Exception:
                    pass
                try:
                    torch.cuda._queued_calls = torch.xpu.lazy_init._queued_calls
                except Exception:
                    pass
                try:
                    torch.cuda._tls = torch.xpu.lazy_init._tls
                except Exception:
                    pass
                try:
                    torch.cuda.threading = torch.xpu.lazy_init.threading
                except Exception:
                    pass
                try:
                    torch.cuda.traceback = torch.xpu.lazy_init.traceback
                except Exception:
                    pass
                try:
                    torch.cuda._lazy_new = torch.xpu._lazy_new
                except Exception:
                    pass

                try:
                    torch.cuda.FloatTensor = torch.xpu.FloatTensor
                except Exception:
                    pass
                try:
                    torch.cuda.FloatStorage = torch.xpu.FloatStorage
                except Exception:
                    pass
                try:
                    torch.cuda.BFloat16Tensor = torch.xpu.BFloat16Tensor
                except Exception:
                    pass
                try:
                    torch.cuda.BFloat16Storage = torch.xpu.BFloat16Storage
                except Exception:
                    pass
                try:
                    torch.cuda.HalfTensor = torch.xpu.HalfTensor
                except Exception:
                    pass
                try:
                    torch.cuda.HalfStorage = torch.xpu.HalfStorage
                except Exception:
                    pass
                try:
                    torch.cuda.ByteTensor = torch.xpu.ByteTensor
                except Exception:
                    pass
                try:
                    torch.cuda.ByteStorage = torch.xpu.ByteStorage
                except Exception:
                    pass
                try:
                    torch.cuda.DoubleTensor = torch.xpu.DoubleTensor
                except Exception:
                    pass
                try:
                    torch.cuda.DoubleStorage = torch.xpu.DoubleStorage
                except Exception:
                    pass
                try:
                    torch.cuda.ShortTensor = torch.xpu.ShortTensor
                except Exception:
                    pass
                try:
                    torch.cuda.ShortStorage = torch.xpu.ShortStorage
                except Exception:
                    pass
                try:
                    torch.cuda.LongTensor = torch.xpu.LongTensor
                except Exception:
                    pass
                try:
                    torch.cuda.LongStorage = torch.xpu.LongStorage
                except Exception:
                    pass
                try:
                    torch.cuda.IntTensor = torch.xpu.IntTensor
                except Exception:
                    pass
                try:
                    torch.cuda.IntStorage = torch.xpu.IntStorage
                except Exception:
                    pass
                try:
                    torch.cuda.CharTensor = torch.xpu.CharTensor
                except Exception:
                    pass
                try:
                    torch.cuda.CharStorage = torch.xpu.CharStorage
                except Exception:
                    pass
                try:
                    torch.cuda.BoolTensor = torch.xpu.BoolTensor
                except Exception:
                    pass
                try:
                    torch.cuda.BoolStorage = torch.xpu.BoolStorage
                except Exception:
                    pass
                try:
                    torch.cuda.ComplexFloatStorage = torch.xpu.ComplexFloatStorage
                except Exception:
                    pass
                try:
                    torch.cuda.ComplexDoubleStorage = torch.xpu.ComplexDoubleStorage
                except Exception:
                    pass
            else:
                try:
                    torch.cuda._initialization_lock = torch.xpu._initialization_lock
                except Exception:
                    pass
                try:
                    torch.cuda._initialized = torch.xpu._initialized
                except Exception:
                    pass
                try:
                    torch.cuda._is_in_bad_fork = torch.xpu._is_in_bad_fork
                except Exception:
                    pass
                try:
                    torch.cuda._lazy_seed_tracker = torch.xpu._lazy_seed_tracker
                except Exception:
                    pass
                try:
                    torch.cuda._queued_calls = torch.xpu._queued_calls
                except Exception:
                    pass
                try:
                    torch.cuda._tls = torch.xpu._tls
                except Exception:
                    pass
                try:
                    torch.cuda.threading = torch.xpu.threading
                except Exception:
                    pass
                try:
                    torch.cuda.traceback = torch.xpu.traceback
                except Exception:
                    pass

            if torch_version < 2.5:
                try:
                    torch.cuda.os = torch.xpu.os
                except Exception:
                    pass
                try:
                    torch.cuda.Device = torch.xpu.Device
                except Exception:
                    pass
                try:
                    torch.cuda.warnings = torch.xpu.warnings
                except Exception:
                    pass
                try:
                    torch.cuda.classproperty = torch.xpu.classproperty
                except Exception:
                    pass
                try:
                    torch.UntypedStorage.cuda = torch.UntypedStorage.xpu
                except Exception:
                    pass

            if torch_version < 2.7:
                try:
                    torch.cuda.Tuple = torch.xpu.Tuple
                except Exception:
                    pass
                try:
                    torch.cuda.List = torch.xpu.List
                except Exception:
                    pass


            # Memory:
            if 'linux' in sys.platform and "WSL2" in os.popen("uname -a").read():
                try:
                    torch.xpu.empty_cache = lambda: None
                except Exception:
                    pass
            try:
                torch.cuda.empty_cache = torch.xpu.empty_cache
            except Exception:
                pass

            if has_ipex:
                try:
                    torch.cuda.memory_summary = torch.xpu.memory_summary
                except Exception:
                    pass
                try:
                    torch.cuda.memory_snapshot = torch.xpu.memory_snapshot
                except Exception:
                    pass
            try:
                torch.cuda.memory = torch.xpu.memory
            except Exception:
                pass
            try:
                torch.cuda.memory_stats = torch.xpu.memory_stats
            except Exception:
                pass
            try:
                torch.cuda.memory_allocated = torch.xpu.memory_allocated
            except Exception:
                pass
            try:
                torch.cuda.max_memory_allocated = torch.xpu.max_memory_allocated
            except Exception:
                pass
            try:
                torch.cuda.memory_reserved = torch.xpu.memory_reserved
            except Exception:
                pass
            try:
                torch.cuda.memory_cached = torch.xpu.memory_reserved
            except Exception:
                pass
            try:
                torch.cuda.max_memory_reserved = torch.xpu.max_memory_reserved
            except Exception:
                pass
            try:
                torch.cuda.max_memory_cached = torch.xpu.max_memory_reserved
            except Exception:
                pass
            try:
                torch.cuda.reset_peak_memory_stats = torch.xpu.reset_peak_memory_stats
            except Exception:
                pass
            try:
                torch.cuda.reset_max_memory_cached = torch.xpu.reset_peak_memory_stats
            except Exception:
                pass
            try:
                torch.cuda.reset_max_memory_allocated = torch.xpu.reset_peak_memory_stats
            except Exception:
                pass
            try:
                torch.cuda.memory_stats_as_nested_dict = torch.xpu.memory_stats_as_nested_dict
            except Exception:
                pass
            try:
                torch.cuda.reset_accumulated_memory_stats = torch.xpu.reset_accumulated_memory_stats
            except Exception:
                pass

            # RNG:
            try:
                torch.cuda.get_rng_state = torch.xpu.get_rng_state
            except Exception:
                pass
            try:
                torch.cuda.get_rng_state_all = torch.xpu.get_rng_state_all
            except Exception:
                pass
            try:
                torch.cuda.set_rng_state = torch.xpu.set_rng_state
            except Exception:
                pass
            try:
                torch.cuda.set_rng_state_all = torch.xpu.set_rng_state_all
            except Exception:
                pass
            try:
                torch.cuda.manual_seed = torch.xpu.manual_seed
            except Exception:
                pass
            try:
                torch.cuda.manual_seed_all = torch.xpu.manual_seed_all
            except Exception:
                pass
            try:
                torch.cuda.seed = torch.xpu.seed
            except Exception:
                pass
            try:
                torch.cuda.seed_all = torch.xpu.seed_all
            except Exception:
                pass
            try:
                torch.cuda.initial_seed = torch.xpu.initial_seed
            except Exception:
                pass

            # C
            if torch_version < 2.3:
                try:
                    torch._C._cuda_getCurrentRawStream = ipex._C._getCurrentRawStream
                except Exception:
                    pass
                ipex._C._DeviceProperties.multi_processor_count = ipex._C._DeviceProperties.gpu_subslice_count
                ipex._C._DeviceProperties.major = 12
                ipex._C._DeviceProperties.minor = 1
                ipex._C._DeviceProperties.L2_cache_size = 16*1024*1024 # A770 and A750
            else:
                try:
                    torch._C._cuda_getCurrentRawStream = torch._C._xpu_getCurrentRawStream
                except Exception:
                    pass
                try:
                    torch._C._XpuDeviceProperties.multi_processor_count = torch._C._XpuDeviceProperties.gpu_subslice_count
                except Exception:
                    pass
                try:
                    torch._C._XpuDeviceProperties.major = 12
                except Exception:
                    pass
                try:
                    torch._C._XpuDeviceProperties.minor = 1
                except Exception:
                    pass
                try:
                    torch._C._XpuDeviceProperties.L2_cache_size = 16*1024*1024 # A770 and A750
                except Exception:
                    pass

            # Fix functions with ipex:
            # torch.xpu.mem_get_info always returns the total memory as free memory
            try:
                torch.xpu.mem_get_info = lambda device=None: [(torch.xpu.get_device_properties(device).total_memory - torch.xpu.memory_reserved(device)), torch.xpu.get_device_properties(device).total_memory]
            except Exception:
                pass
            try:
                torch.cuda.mem_get_info = torch.xpu.mem_get_info
            except Exception:
                pass
            try:
                torch._utils._get_available_device_type = lambda: "xpu"
            except Exception:
                pass
            try:
                torch.has_cuda = True
            except Exception:
                pass
            try:
                torch.cuda.has_half = True
            except Exception:
                pass
            try:
                torch.cuda.is_bf16_supported = getattr(torch.xpu, "is_bf16_supported", lambda *args, **kwargs: True)
            except Exception:
                pass
            try:
                torch.cuda.is_fp16_supported = lambda *args, **kwargs: True
            except Exception:
                pass
            try:
                torch.backends.cuda.is_built = lambda *args, **kwargs: True
            except Exception:
                pass
            try:
                torch.version.cuda = "12.1"
            except Exception:
                pass
            try:
                torch.cuda.get_arch_list = getattr(torch.xpu, "get_arch_list", lambda: ["pvc", "dg2", "ats-m150"])
            except Exception:
                pass
            try:
                torch.cuda.get_device_capability = lambda *args, **kwargs: (12,1)
            except Exception:
                pass
            try:
                torch.cuda.get_device_properties.major = 12
            except Exception:
                pass
            try:
                torch.cuda.get_device_properties.minor = 1
            except Exception:
                pass
            try:
                torch.cuda.get_device_properties.L2_cache_size = 16*1024*1024 # A770 and A750
            except Exception:
                pass
            try:
                torch.cuda.ipc_collect = lambda *args, **kwargs: None
            except Exception:
                pass
            try:
                torch.cuda.utilization = lambda *args, **kwargs: 0
            except Exception:
                pass

            device_supports_fp64 = ipex_hijacks()
            try:
                from .diffusers import ipex_diffusers
                ipex_diffusers(device_supports_fp64=device_supports_fp64)
            except Exception: # pylint: disable=broad-exception-caught
                pass
            torch.cuda.is_xpu_hijacked = True
    except Exception as e:
        return False, e
    return True, None
