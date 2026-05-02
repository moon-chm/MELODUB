import os
import sys
import torch
import psutil
import platform
import subprocess
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("MELODUB.HealthCheck")

def check_gpu():
    logger.info("Checking GPU / CUDA status...")
    if not torch.cuda.is_available():
        logger.error("CUDA NOT AVAILABLE - Pipeline will fall back to CPU (Slow/Unstable)")
        return False
    
    device_name = torch.cuda.get_device_name(0)
    total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    logger.info(f"  - Device: {device_name}")
    logger.info(f"  - Total VRAM: {total_mem:.2f} GB")
    
    if total_mem < 4.0:
        logger.warning("VRAM < 4GB. Phase 4 (XTTS) might OOM.")
    
    return True

def check_disk():
    logger.info("Checking Disk Space...")
    path = os.getcwd()
    usage = psutil.disk_usage(path)
    free_gb = usage.free / (1024**3)
    logger.info(f"  - Free Space: {free_gb:.2f} GB")
    
    if free_gb < 10.0:
        logger.warning("Low disk space (< 10GB). Large audio assets might fail.")
    
    return free_gb >= 2.0

def check_versions():
    logger.info("Checking Critical Versions...")
    try:
        import sortedcontainers # Just a test import
    except: pass
    
    logger.info(f"  - Torch: {torch.__version__}")
    try:
        import transformers
        logger.info(f"  - Transformers: {transformers.__version__}")
    except ImportError:
        logger.error("  - Transformers NOT INSTALLED")
        return False
        
    try:
        from TTS.api import TTS
        logger.info("  - Coqui-TTS: Installed")
    except ImportError:
        logger.info("  - Coqui-TTS: Not installed in this environment")

    return True

def main():
    logger.info("="*40)
    logger.info("MELODUB SYSTEM HEALTH CHECK")
    logger.info(f"OS: {platform.system()} {platform.release()}")
    logger.info(f"Python: {sys.version.split()[0]}")
    logger.info("="*40)
    
    results = {
        "GPU": check_gpu(),
        "Disk": check_disk(),
        "Versions": check_versions()
    }
    
    logger.info("="*40)
    if all(results.values()):
        logger.info("HEALTH CHECK PASSED")
        sys.exit(0)
    else:
        logger.error("HEALTH CHECK FAILED - Resolve warnings/errors before proceeding")
        sys.exit(1)

if __name__ == "__main__":
    main()
