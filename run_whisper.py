import os

# --- CORE HARDENING: Force CPU if needed before any torch imports ---
# If this is being run via the orchestrator, it should respect the environment settings
# but we explicitly check here for safety.
if os.environ.get("MELODUB_FORCE_CPU") == "true":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import argparse
import json
import logging
import torch

# Setup basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("MELODUB.run_whisper")

# Add project root to sys.path to allow imports from services/utils
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

logger.info(f"[DEBUG] Torch version: {torch.__version__}")
logger.info(f"[DEBUG] CUDA available: {torch.cuda.is_available()}")

def main():
    parser = argparse.ArgumentParser(description="MELODUB - WhisperX Standalone Transcription")
    parser.add_argument("vocals_path", help="Path to the vocals WAV file")
    parser.add_argument("output_dir", help="Directory to save the transcript")
    parser.add_argument("--model", default="large-v2", help="Whisper model size")
    parser.add_argument("--device", default="cpu", help="Device to use (cpu/cuda)")
    parser.add_argument("--language", default=None, help="Force language code")
    
    args = parser.parse_args()
    
    try:
        from services.whisperx_service import WhisperXService
    except ImportError as e:
        logger.error(f"Failed to import WhisperXService. Ensure dependencies are installed in this venv. Error: {e}")
        sys.exit(1)

    logger.info(f"[PHASE 2] STARTING WHISPERX TRANSCRIPTION")
    logger.info(f"Input: {args.vocals_path}")
    logger.info(f"Working Directory: {args.output_dir}")

    # Initialize Service
    compute_type = "int8" if args.device == "cpu" else "float16"
    service = WhisperXService(model_size=args.model, device=args.device, compute_type=compute_type)
    
    # Run Transcription
    result = service.transcribe(args.vocals_path, force_language=args.language)
    
    if not result:
        logger.error("[PHASE 2] WHISPERX ERROR: Transcription failed.")
        sys.exit(1)

    # Save output to transcript_enriched.json (as per user requirement, even if not yet enriched)
    output_path = os.path.join(args.output_dir, "transcript_enriched.json")
    
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info(f"[PHASE 2] WHISPERX SUCCESS: Saved raw transcript to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save transcript: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
