import os
import sys
import subprocess
import argparse
import logging
import yaml
import glob
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("MELODUB.Orchestrator")

# Absolute Paths
PROJECT_ROOT = r"D:\MELODUB"
VENV_AUDIO_PY = os.path.join(PROJECT_ROOT, "venv_audio", "Scripts", "python.exe")
VENV_WHISPER_PY = os.path.join(PROJECT_ROOT, "venv_whisper", "Scripts", "python.exe")

MAIN_SCRIPT = os.path.join(PROJECT_ROOT, "main.py")
WHISPER_SCRIPT = os.path.join(PROJECT_ROOT, "run_whisper.py")

def load_configs():
    """Loads both pipeline and runtime configurations."""
    pipeline_config_path = os.path.join(PROJECT_ROOT, "configs", "pipeline_config.yaml")
    runtime_config_path = os.path.join(PROJECT_ROOT, "configs", "runtime_config.yaml")
    
    config = {}
    
    try:
        if os.path.exists(pipeline_config_path):
            with open(pipeline_config_path, "r") as f:
                config.update(yaml.safe_load(f) or {})
        
        if os.path.exists(runtime_config_path):
            with open(runtime_config_path, "r") as f:
                config.update(yaml.safe_load(f) or {})
        
        return config
    except Exception as e:
        logger.error(f"Failed to load configs: {e}")
        sys.exit(1)

def find_latest_output_dir(input_path, output_dir_base):
    """Finds the most recent output folder for a given input file."""
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    pattern = os.path.join(PROJECT_ROOT, output_dir_base, f"{base_name}_*")
    folders = [f for f in glob.glob(pattern) if os.path.isdir(f)]
    if not folders:
        return None
    # Sort by creation time (or name since it has timestamp YYYYMMDD_HHMMSS)
    return max(folders, key=os.path.getctime)

def validate_resume_files(resume_from, output_dir):
    """Checks if required files exist for the target resume phase."""
    if not output_dir or not os.path.exists(output_dir):
        return False, "Output directory does not exist"

    # Define requirements for each resume level
    requirements = {
        2: ["vocals.wav", "instrumentals.wav", "analysis.json"], # Needs Phase 1 output
        3: ["transcript_enriched.json", "analysis.json"],       # Needs Phase 2 output
        4: ["translated_segments.json", "vocals.wav"],         # Needs Phase 3 output
        5: ["raw_synthesized_vocals.wav", "synthesis_map.json", "instrumentals.wav"], # Needs Phase 4 output
        6: ["aligned_vocals.wav", "synthesis_map.json"]                              # Needs Phase 5 output
    }

    if resume_from not in requirements:
        return True, "Start from scratch"

    missing = []
    for f in requirements[resume_from]:
        path = os.path.join(output_dir, f)
        if not os.path.exists(path):
            missing.append(f)
    
    if missing:
        return False, f"Missing required files for Phase {resume_from}: {', '.join(missing)}"
    
    return True, "Validation successful"

def check_dependencies(python_exe):
    """Startup validation: Check for critical dependencies."""
    venv_name = os.path.basename(os.path.dirname(os.path.dirname(python_exe)))
    try:
        # Check torch and torchaudio compatibility
        check_script = "import torch; import torchaudio; import numpy; " \
                       "print(f'torch {torch.__version__}'); " \
                       "print(f'torchaudio {torchaudio.__version__}'); " \
                       "print(f'numpy {numpy.__version__}')"
        
        result = subprocess.run([python_exe, "-c", check_script], capture_output=True, text=True, check=True)
        logger.info(f"Dependency check for {venv_name}:")
        for line in result.stdout.strip().split('\n'):
            logger.info(f"  - {line}")
            
    except Exception as e:
        logger.warning(f"Dependency check failed for {venv_name}: {e}")
        logger.warning("Pipeline will attempt to proceed, but may encounter stability issues.")

def run_step(command, step_name, device="cpu", force_cpu=False):
    """Executes a pipeline step as a subprocess with environment isolation."""
    logger.info(f"[{step_name}] START")
    logger.info(f"[{step_name}] DEVICE: {device}")
    
    # Environment Isolation
    custom_env = os.environ.copy()
    if force_cpu:
        custom_env["CUDA_VISIBLE_DEVICES"] = ""
        custom_env["MELODUB_FORCE_CPU"] = "true"
    
    # Bypass interactive license prompts for Coqui-TTS
    custom_env["COQUI_TOS_AGREED"] = "1"
    
    try:
        result = subprocess.run(command, check=True, text=True, env=custom_env)
        logger.info(f"[{step_name}] SUCCESS")
        return result
    except subprocess.CalledProcessError as e:
        logger.error(f"[{step_name}] ERROR: Execution failed with exit code {e.returncode}")
        # Fail-Safe: Stop pipeline cleanly but preserve intermediate outputs
        sys.exit(e.returncode)
    except Exception as e:
        logger.error(f"[{step_name}] CRITICAL ERROR: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="MELODUB - Single Command Orchestrator (Hardened)")
    parser.add_argument("input", help="Path to input audio file")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU mode for all phases")
    parser.add_argument("--resume-from", type=int, choices=range(1, 7), default=1, 
                        help="Resume pipeline from a specific phase (1:Scratch, 2:Whisper, 3:Translation, 4:Voice, 5:Align, 6:Mix)")
    parser.add_argument("--output-dir", help="Specific output directory to use (defaults to latest if resuming)")
    args = parser.parse_args()

    input_path = os.path.abspath(args.input)
    if not os.path.exists(input_path):
        logger.error(f"Input file not found: {input_path}")
        sys.exit(1)

    config = load_configs()
    output_dir_base = config.get('paths', {}).get('output_dir', 'outputs')

    # Resume Logic
    output_dir = None
    if args.resume_from > 1:
        if args.output_dir:
            output_dir = os.path.abspath(args.output_dir)
        else:
            output_dir = find_latest_output_dir(input_path, output_dir_base)
            if not output_dir:
                logger.critical(f"[FAIL FAST] No existing output directory found for {input_path}. Cannot resume.")
                sys.exit(1)
        
        logger.info(f"[RESUME MODE] Resuming from Phase {args.resume_from} in folder: {output_dir}")
        valid, msg = validate_resume_files(args.resume_from, output_dir)
        if not valid:
            logger.critical(f"[FAIL FAST] Dependency validation failed: {msg}")
            sys.exit(1)
    else:
        # Standard run - Create a unique output folder
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.abspath(os.path.join(PROJECT_ROOT, output_dir_base, f"{base_name}_{timestamp}"))
        os.makedirs(output_dir, exist_ok=True)

    # Global Device Logic
    force_cpu = args.force_cpu or config.get('force_cpu', False)
    import torch
    system_cuda = torch.cuda.is_available() and not force_cpu
    detected_device = "cuda" if system_cuda else "cpu"
    
    if force_cpu:
        logger.info("Environment initialized in FORCE-CPU mode.")

    # Startup Validation
    check_dependencies(VENV_AUDIO_PY)
    check_dependencies(VENV_WHISPER_PY)

    logger.info("="*40)
    logger.info("MELODUB PIPELINE INITIALIZED")
    logger.info(f"Detected Device: {detected_device}")
    logger.info(f"Input: {input_path}")
    logger.info(f"Output: {output_dir}")
    if args.resume_from > 1: logger.info(f"Mode: RESUME FROM PHASE {args.resume_from}")
    logger.info("="*40)

    # --- PHASE 1: Separation ---
    if args.resume_from <= 1:
        run_step([
            VENV_AUDIO_PY,
            MAIN_SCRIPT,
            input_path,
            "--output-dir", output_dir,
            "--phase1-only"
        ], "PHASE 1 (Separation)", device=detected_device, force_cpu=force_cpu)
    else:
        logger.info("[SKIPPED] Phase 1 (Separation) - already completed")

    # --- PHASE 2: WhisperX ---
    if args.resume_from <= 2:
        vocals_path = os.path.join(output_dir, "vocals.wav")
        whisper_model = config.get('models', {}).get('whisper_model', 'large-v2')
        run_step([
            VENV_WHISPER_PY,
            WHISPER_SCRIPT,
            vocals_path,
            output_dir,
            "--model", whisper_model,
            "--device", detected_device
        ], "PHASE 2 (WhisperX)", device=detected_device, force_cpu=force_cpu)
    else:
        logger.info("[SKIPPED] Phase 2 (Transcription) - already completed")

    # --- PHASE 3-6: Completion ---
    # The final main.py step always skips Phase 1 and 2 because the orchestrator 
    # handles them sequentially in their own venvs first.
    skip_args = ["--skip-phase1", "--skip-phase2"]
    
    # Map additional resume levels
    if args.resume_from >= 4: skip_args.append("--skip-phase3")
    if args.resume_from >= 5: skip_args.append("--skip-phase4")
    if args.resume_from >= 6: skip_args.append("--skip-phase5")

    run_step([
        VENV_AUDIO_PY,
        MAIN_SCRIPT,
        input_path,
        "--output-dir", output_dir
    ] + skip_args, "PHASE 3-6 (Completion)", device=detected_device, force_cpu=force_cpu)

    logger.info("=" * 40)
    logger.info("MELODUB PIPELINE COMPLETED SUCCESSFULLY")
    logger.info(f"Assets: {output_dir}")
    logger.info("=" * 40)

if __name__ == "__main__":
    main()
