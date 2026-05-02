# import whisperx (Moved inside methods)
import gc
import logging
import torch
import os

logger = logging.getLogger("MELODUB.services.whisperx")

class WhisperXService:
    def __init__(self, model_size="large-v2", device="cpu", compute_type="float16"):
        """
        Initializes WhisperX service.
        Note: float16 is better for GPU, use int8 for CPU.
        """
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.model = None
        self.align_model = None
        self.align_metadata = None

    def load_models(self, language_code=None):
        """Loads transcription and alignment models."""
        try:
            if self.model is None:
                import whisperx
                logger.info(f"Loading WhisperX model: {self.model_size} on {self.device}...")
                self.model = whisperx.load_model(self.model_size, self.device, compute_type=self.compute_type)
            
            if language_code and self.align_model is None:
                import whisperx
                logger.info(f"Loading alignment model for language: {language_code} on {self.device}...")
                self.align_model, self.align_metadata = whisperx.load_align_model(
                    language_code=language_code, device=self.device
                )
            return True
        except Exception as e:
            logger.error(f"Error loading WhisperX models: {e}")
            return False

    def transcribe(self, audio_path, batch_size=16, force_language=None):
        """
        Transcribes audio and returns segments with word-level timestamps.
        """
        logger.info(f"Transcribing {audio_path}...")
        
        try:
            import whisperx
            # 1. Load audio
            audio = whisperx.load_audio(audio_path)
            
            # 2. Transcribe
            self.load_models()
            result = self.model.transcribe(audio, batch_size=batch_size, language=force_language)
            
            detected_language = result["language"]
            logger.info(f"Detected language: {detected_language}")
            
            # 3. Align
            self.load_models(language_code=detected_language)
            logger.info("Aligning segments to word-level timestamps...")
            import whisperx
            result_aligned = whisperx.align(
                result["segments"], 
                self.align_model, 
                self.align_metadata, 
                audio, 
                self.device, 
                return_char_alignments=False
            )
            
            # result_aligned contains 'segments' and 'word_segments'
            return {
                "language": detected_language,
                "segments": result_aligned["segments"],
                "word_segments": result_aligned.get("word_segments", [])
            }
            
        except Exception as e:
            logger.error(f"WhisperX transcription/alignment failed: {e}")
            return None
        finally:
            # Cleanup to free VRAM if needed
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()

