import os
import logging
from services.demucs_service import DemucsService
from utils.audio_utils import combine_stems

logger = logging.getLogger("MELODUB.pipeline.separation")

def separate_layers(audio_path, output_dir, model_name="htdemucs_ft"):
    """
    Phase 1: Stem Separation
    Split audio into vocals and instrumentals.
    """
    logger.info(f"Starting Phase 1: Stem Separation for {audio_path}")
    
    # 1. Initialize and run Demucs
    # We use CPU by default unless configured otherwise in config
    demucs = DemucsService(model=model_name, device="cpu")
    success = demucs.separate(audio_path, output_dir)
    
    if not success:
        logger.error("Phase 1: Demucs separation failed.")
        return None
    
    # 2. Get stem paths
    stems = demucs.get_stem_paths(audio_path, output_dir)
    
    # 3. Create instrumental = drums + bass + other
    instrumental_stems = [stems['drums'], stems['bass'], stems['other']]
    instrumental_output = os.path.join(output_dir, "instrumentals.wav")
    
    logger.info("Combining stems into instrumentals.wav...")
    final_instrumental = combine_stems(instrumental_stems, instrumental_output)
    
    if not final_instrumental:
        logger.error("Failed to create instrumentals.wav")
        return None
    
    # 4. Copy/Move vocals to the main output directory for Phase 2
    vocals_output = os.path.join(output_dir, "vocals.wav")
    if os.path.exists(stems['vocals']):
        import shutil
        shutil.copy(stems['vocals'], vocals_output)
        logger.info(f"Isolated vocals saved to {vocals_output}")
    else:
        logger.error("Vocals stem not found!")
        return None

    return {
        "vocals": vocals_output,
        "instrumentals": instrumental_output,
        "stems": stems
    }
