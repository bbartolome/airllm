from sys import platform
import platform as _host_platform

from ._platform_guard import check_macos_arch

check_macos_arch(platform, _host_platform.machine())

is_on_mac_os = False

if platform == "darwin":
    is_on_mac_os = True

from ._exports import export_torch_classes

if is_on_mac_os:
    from .bonsai_mlx.model import AirLLMBonsaiMlx
    from .airllm_llama_mlx import AirLLMLlamaMlx
    from .auto_model import AutoModel
    export_torch_classes(globals(), __name__)
else:
    export_torch_classes(globals(), __name__)
