import requests
import json
import logging
import time

logger = logging.getLogger("MELODUB.services.llm")

class LLMService:
    def __init__(self, base_url="https://api.groq.com/openai/v1", model="llama-3.3-70b-versatile", api_key=None, timeout=120):
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def chat_completion(self, messages, temperature=0.7):
        """
        Sends a chat completion request to LM Studio with retry logic.
        """
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 4096,
            "top_p": 0.9,
            "stream": False
        }
        
        headers = {
            "Content-Type": "application/json"
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            
        for attempt in range(3):
            try:
                logger.info(f"Sending request to LLM ({self.model}) at {url} (Attempt {attempt+1}/3)...")
                response = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
                response.raise_for_status()
                
                data = response.json()
                content = data['choices'][0]['message']['content']
                
                # Response Completeness Check
                if not content or len(content.strip()) < 50:
                    logger.warning(f"LLM response too short or empty (len={len(content) if content else 0}). Retrying...")
                    time.sleep(2)
                    continue
                    
                return content
                
            except Exception as e:
                logger.error(f"LLM request attempt {attempt+1} failed: {e}")
                if attempt < 2:
                    logger.info("Waiting 2 seconds before retry...")
                    time.sleep(2)
                else:
                    logger.error("All LLM retry attempts failed.")
        
        return None

    def validate_json_response(self, content):
        """Parses and validates if response is valid JSON."""
        try:
            return json.loads(content)
        except Exception as e:
            logger.error(f"Failed to parse LLM JSON response: {e}")
            return None
