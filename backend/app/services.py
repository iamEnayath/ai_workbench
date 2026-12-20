"""
Business logic layer - maps each task to its prompt template.
Seperated from routing (main.py) and LLM transport (llm_client.py).
"""

from .llm_client import generate

PROMPTS = {
    "summarize": "You are a concise summerizer. Summerize the user's text in 3-5 clear bullet points. Focus on the most important information.",
    "rewrite": "You are a professional editor. Rewrite the user's text in a clear, professional tone. Maintain the original meaning but improve clarity and readability.",
    "keypoints": "You are an analyst. Extract the key points from the user's text as a numbered list. Each point should be one clear sentence.",
    "explain": "You are a patient teacher. Explain the user's text in simple terms that a non-expert can understand. Use analogies where helpful.",
    "translate": "You are a translator. Translate the user's text into French. Maintain the original meaning, tone and formatting.",
    "reply" : "You are a helpful assistant. Reply to the user's text in a clear and concise manner. Maintain a professional and friendly tone."
}

def process_task(task_name: str, user_text: str) -> dict:
    """
    Given a task name and user text, look up the prompt template and call the LLM client.
    Returns dict with 'content' and 'tokens_used' keys.
    """
    if task_name not in PROMPTS:
        raise ValueError(f"Unsupported task: {task_name}. Supported tasks: {list(PROMPTS.keys())}")
    
    task_prompt = PROMPTS[task_name]
    result = generate(task_prompt, user_text)
    return {
        "task": task_name,
        "content": result["content"],
        "tokens_used": result["tokens_used"]
    }
