"""
Provider- accessible LLM client for interacting with various language models.
Architecture: defines a common interface - swap providers by changing the config, not code.
Currently implements: OpenAI. Same pattern can be used for other providers (Anthropic, Cohere, etc.)
"""

import os
from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv('LLM_PROVIDER', 'openai')
MODEL = os.getenv('LLM_MODEL', 'gpt-4.1-mini')

def generate (task_prompt:str, user_text:str) -> dict:
    """
    Send a completion request to the LLM provider with the given task prompt and user text.
    Returns dict with 'content', 'tokens_used' keys.
    """
    if PROVIDER == 'openai':
        return _call_openai(task_prompt, user_text)
    else:
        raise ValueError(f"Unsupported LLM provider: {PROVIDER}")
    
def _call_openai(task_prompt:str, user_text:str) -> dict:
    """
    Call the OpenAI API with the given task prompt and user text.
    Returns dict with 'content', 'tokens_used' keys.
    """
    from openai import OpenAI, RateLimitError, AuthenticationError, APIConnectionError

    api_key = os.getenv('OPENAI_API_KEY')

    print(f"Calling OpenAI API with model: {MODEL}, task prompt: {task_prompt}, dummy val : {api_key[:10]}...")

    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not found in environment variables. Please set it in your .env file.")

    client = OpenAI(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model= MODEL,
            messages= [
                {"role": "system", 'content': task_prompt},
                {"role": "user", "content": user_text}
            ],
            temperature= 0.7,
            max_tokens=10000
        )
        return {
            "content": response.choices[0].message.content,
            "tokens_used": response.usage.total_tokens if response.usage else None
        }
    except AuthenticationError as ae:
        raise ValueError(f"AuthenticationError:: Invalid API key. Check your OPENAI_API_KEY in the .env file.Status: {ae.status_code}.Details: {ae.message}) Error: {str(ae)}")
    except RateLimitError:
        raise RuntimeError("RateLimitError:: Rate limit exceeded. Please Wait and try again.")
    except APIConnectionError:
        raise ConnectionError("APIConnectionError:: Cannot connect to LLM API. Check your network connection.")
    except Exception as ex:
        raise RuntimeError(f"Unexpected error: {ex}")
    
def get_provider_info() -> dict:
    """
    Returns information about the current LLM provider and model.
    """
    return {
        "provider": PROVIDER,
        "model": MODEL
    }