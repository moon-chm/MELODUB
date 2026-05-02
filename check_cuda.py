import torch
import sys

def check_cuda():
    print("--- CUDA Validation ---")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if not cuda_available:
        print("ERROR: CUDA is not available. PyTorch might have installed the CPU version.")
        sys.exit(1)
        
    cuda_version = torch.version.cuda
    print(f"PyTorch CUDA Version: {cuda_version}")
    
    if cuda_version is None:
        print("ERROR: torch.version.cuda is None.")
        sys.exit(1)
        
    device_count = torch.cuda.device_count()
    print(f"Device Count: {device_count}")
    
    for i in range(device_count):
        print(f"Device {i}: {torch.cuda.get_device_name(i)}")
        
    print("--- Assertion Check ---")
    assert torch.cuda.is_available(), "CUDA not available"
    print("SUCCESS: CUDA Validation Passed.")

if __name__ == "__main__":
    try:
        check_cuda()
    except Exception as e:
        print(f"EXCEPTION during validation: {e}")
        sys.exit(1)
