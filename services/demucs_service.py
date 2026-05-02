import os
import subprocess
import logging
import shutil

logger = logging.getLogger("MELODUB.services.demucs")

class DemucsService:
    def __init__(self, model="htdemucs_ft", device="cpu"):
        self.model = model
        self.device = device

    def separate(self, input_path, output_dir):
        """
        Runs Demucs separation on the input file.
        """
        logger.info(f"Running Demucs ({self.model}) on {input_path}...")
        
        try:
            import sys
            # Use the demucs_patcher wrapper to ensure safe torchaudio handling
            # without requiring global site-packages overrides.
            patcher_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "utils", "demucs_patcher.py")
            
            cmd = [
                sys.executable,
                patcher_path,
                "-n", self.model,
                "-o", output_dir,
                "--device", self.device,
                input_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                logger.error(f"Demucs command failed with error: {result.stderr}")
                return False
            
            logger.info("Demucs separation completed successfully.")
            return True
            
        except Exception as e:
            logger.error(f"Error during Demucs separation: {e}")
            return False

    def get_stem_paths(self, input_path, output_dir):
        """
        Returns a dictionary of paths to the separated stems.
        Demucs usually creates: output_dir/model_name/filename/stem.wav
        """
        base_filename = os.path.splitext(os.path.basename(input_path))[0]
        # Fixed path structure for Demucs
        stems_dir = os.path.join(output_dir, self.model, base_filename)
        
        stems = {
            "vocals": os.path.join(stems_dir, "vocals.wav"),
            "drums": os.path.join(stems_dir, "drums.wav"),
            "bass": os.path.join(stems_dir, "bass.wav"),
            "other": os.path.join(stems_dir, "other.wav")
        }
        
        # Verify they exist
        for name, path in stems.items():
            if not os.path.exists(path):
                logger.warning(f"Stem file not found: {path} (Name: {name})")
        
        return stems
