import os
import requests
import logging
import time
from typing import Optional

logger = logging.getLogger("MELODUB.services.remote_xtts")

class RemoteXTTSService:
    def __init__(self, api_url: str, timeout: tuple = (3, 20), max_retries: int = 2):
        self.api_url = api_url
        self.timeout = timeout
        self.max_retries = max_retries
        
        # Load token from environment (Strict Security Constraint)
        self.hf_token = os.getenv("HF_TOKEN")
        if not self.hf_token:
            raise ValueError("HF_TOKEN not set in environment")

    def synthesize(self, text: str) -> Optional[bytes]:
        """
        Synthesizes text using the HuggingFace Inference API for coqui/XTTS-v2.
        Returns: raw audio bytes or None if failed.
        """
        if not self.hf_token:
            logger.error("HF_TOKEN missing. Abborting.")
            return None

        headers = {
            "Authorization": f"Bearer {self.hf_token}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "inputs": text
        }

        for attempt in range(self.max_retries + 1):
            try:
                logger.info(f"[*] Calling HF Inference API (Attempt {attempt + 1}) | Chunk: '{text[:30]}...'")
                start_time = time.time()
                
                # Ensure timeout is a tuple for requests
                req_timeout = tuple(self.timeout) if isinstance(self.timeout, (list, tuple)) else self.timeout
                
                response = requests.post(
                    self.api_url,
                    json=payload,
                    headers=headers,
                    timeout=req_timeout
                )
                
                latency = time.time() - start_time
                
                # 1. Check for success (200 OK)
                if response.status_code == 200:
                    audio_bytes = response.content
                    
                    # 2. Response Validation (Safe Engineering Guardrail)
                    if len(audio_bytes) < 1000:
                        raise Exception("Invalid or empty audio response")
                        
                    logger.info(f"[+] HF Synthesis Success | Latency: {latency:.2f}s | Bytes: {len(audio_bytes)}")
                    return audio_bytes
                
                # 2. Check for 4xx (Bad Request - Do NOT retry)
                elif 400 <= response.status_code < 500:
                    logger.error(f"[!] HF Client Error {response.status_code}: {response.text}")
                    return None # Fail fast on client errors
                
                # 3. Check for 5xx (Server Error - Retryable)
                elif 500 <= response.status_code < 600:
                    logger.error(f"[!] HF Server Error {response.status_code}. Retry {attempt+1}/{self.max_retries}")
                    # Continue to retry logic
                
            except requests.exceptions.Timeout:
                logger.error(f"[!] HF API Timeout after {self.timeout}s. Retry {attempt+1}/{self.max_retries}")
            except Exception as e:
                logger.error(f"[!] HF API Error: {e}")
                return None # Fatal error
            
            if attempt < self.max_retries:
                wait_time = 2 ** attempt
                logger.info(f"[*] Retrying in {wait_time}s...")
                time.sleep(wait_time)
                
        return None

if __name__ == "__main__":
    # Smoke Test script
    import argparse
    logging.basicConfig(level=logging.INFO)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", default="This is a test sentence for the HuggingFace integration.")
    args = parser.parse_args()
    
    # New URL for XTTS-v2 (HF moved to serverless v2 router)
    URL = "https://router.huggingface.co/hf-inference/models/coqui/XTTS-v2"
    
    service = RemoteXTTSService(api_url=URL)
    audio = service.synthesize(args.test)
    
    if audio:
        with open("test.wav", "wb") as f:
            f.write(audio)
        print("Success! Audio saved to test.wav")
    else:
        print("Failed.")
