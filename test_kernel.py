import torch
import time

def test_runtime():
    print("--- Runtime Kernel Check ---")
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available at runtime check.")
        return False
        
    print(f"Using Device: {torch.cuda.get_device_name(0)}")
    
    # Create large tensors
    size = 4096
    print(f"Allocating {size}x{size} tensors on GPU...")
    x = torch.rand(size, size, device='cuda')
    y = torch.rand(size, size, device='cuda')
    
    print("Executing Matrix Multiplication...")
    start_time = time.time()
    z = torch.matmul(x, y)
    torch.cuda.synchronize() # Wait for kernels to finish
    end_time = time.time()
    
    print(f"Success! Result shape: {z.shape}")
    print(f"Time taken: {end_time - start_time:.4f} seconds")
    
    # Check for NaNs/Infs
    if torch.isnan(z).any() or torch.isinf(z).any():
        print("ERROR: Result contains NaNs or Infs. Kernel might be broken.")
        return False
        
    print("SUCCESS: Runtime Kernel Execution Verified.")
    return True

if __name__ == "__main__":
    if test_runtime():
        exit(0)
    else:
        exit(1)
