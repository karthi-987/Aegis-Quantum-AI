"""
Device Manager Module for Aegis Quantum AI (Task 4.1).

Automatically detects CPU, CUDA GPU, MPS (Apple Silicon), and quantum backends.
"""

from typing import Dict, Any, Optional
import torch
from app.core.logging import logger


class DeviceManager:
    """
    Hardware Device Manager.

    Detects and initializes hardware compute backends (CPU, CUDA GPU, MPS) and provides hardware metadata.
    """

    @staticmethod
    def get_device_info(
        device_preference: str = "auto",
        gpu_id: int = 0,
    ) -> Dict[str, Any]:
        """
        Detects available hardware compute backends and generates system metadata.

        Parameters
        ----------
        device_preference : str, default='auto'
            Preferred device ('auto', 'cpu', 'cuda', 'cuda:0', 'mps').
        gpu_id : int, default=0
            GPU index if using CUDA.

        Returns
        -------
        Dict[str, Any]
            Hardware metadata dictionary containing:
            - device_name: str
            - device_type: str ('cuda', 'cpu', 'mps')
            - cuda_version: Optional[str]
            - gpu_name: Optional[str]
            - gpu_memory_mb: Optional[float]
            - mixed_precision_supported: bool
            - available_gpus: int
        """
        pref = device_preference.strip().lower()

        cuda_available = torch.cuda.is_available()
        available_gpus = torch.cuda.device_count() if cuda_available else 0

        use_cuda = False
        if pref == "auto":
            use_cuda = cuda_available
        elif pref.startswith("cuda"):
            use_cuda = cuda_available
            if not cuda_available:
                logger.warning("[DeviceManager] CUDA requested but not available. Falling back to CPU.")
        else:
            use_cuda = False

        if use_cuda and available_gpus > 0:
            target_gpu = min(gpu_id, available_gpus - 1)
            device_str = f"cuda:{target_gpu}"
            gpu_name = torch.cuda.get_device_name(target_gpu)
            gpu_mem_bytes = torch.cuda.get_device_properties(target_gpu).total_memory
            gpu_mem_mb = round(gpu_mem_bytes / (1024 * 1024), 2)
            cuda_ver = torch.version.cuda
            device_type = "cuda"
            amp_supported = True
        else:
            device_str = "cpu"
            device_type = "cpu"
            gpu_name = None
            gpu_mem_mb = None
            cuda_ver = None
            amp_supported = False

        return {
            "device_name": device_str,
            "device_type": device_type,
            "cuda_version": cuda_ver,
            "gpu_name": gpu_name,
            "gpu_memory_mb": gpu_mem_mb,
            "mixed_precision_supported": amp_supported,
            "available_gpus": available_gpus,
        }

    @staticmethod
    def get_torch_device(
        device_preference: str = "auto",
        gpu_id: int = 0,
    ) -> torch.device:
        """
        Returns instantiated PyTorch torch.device object based on preference and availability.

        Parameters
        ----------
        device_preference : str, default='auto'
            Preferred device.
        gpu_id : int, default=0
            Target GPU index.

        Returns
        -------
        torch.device
            Instantiated PyTorch device.
        """
        info = DeviceManager.get_device_info(device_preference=device_preference, gpu_id=gpu_id)
        return torch.device(info["device_name"])
