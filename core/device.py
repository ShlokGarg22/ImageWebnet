import torch
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_device() -> torch.device:
    """
    Detects and returns the best available device (CUDA GPU or CPU).
    
    Returns:
        torch.device: The device to be used for computation.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        logger.info(f"🚀 GPU Detected: {device_name}")
    else:
        device = torch.device("cpu")
        logger.info("⚠️  GPU not found. Falling back to CPU.")
    
    return device

def to_numpy(tensor: torch.Tensor):
    """
    Helper to convert a tensor to a numpy array, handling device movement.
    
    Args:
        tensor (torch.Tensor): Input tensor.
        
    Returns:
        numpy.ndarray: Numpy array on CPU.
    """
    return tensor.detach().cpu().numpy()
