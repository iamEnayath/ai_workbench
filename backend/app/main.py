"""
AI Workbench API - FastAPI application.
Routing layer only: receives requests, calls the LLM, and returns responses.
"""

from fastapi import FastAPI, HTTPException
from .models import HealthResponse, TextRequest, TextResponse
from .services import process_task
from .llm_client import get_provider_info

app = FastAPI(
    title="AI Workbench API",
    description="A multi-task LLM-powered text processing service.",
    version="1.0.0"
)

@app.get("/health", response_model=HealthResponse)
def health_check():
    """
    Health check endpoint. Returns the status of the API and the LLM provider.
    """
    provider_info = get_provider_info()
    return HealthResponse(
        status="healthy",
        **provider_info
    )

@app.post("/summarize", response_model=TextResponse)
def summarize(request: TextRequest):
    """
    Summarize the provided text using the LLM.
    """
    return _handle_task("summarize", request.text)

@app.post("/rewrite", response_model=TextResponse)
def rewrite(request: TextRequest):
    """
    Rewrite the provided text using the LLM.
    """
    return _handle_task("rewrite", request.text)

@app.post("/keypoints", response_model=TextResponse)
def keypoints(request: TextRequest):
    """
    Extract key points from the provided text using the LLM.
    """
    return _handle_task("keypoints", request.text)

@app.post("/explain", response_model=TextResponse)
def explain(request: TextRequest):
    """
    Explain the provided text in simple terms using the LLM.
    """
    return _handle_task("explain", request.text)

@app.post("/translate", response_model=TextResponse)
def translate(request: TextRequest):
    """
    Translate the provided text into French using the LLM.
    """
    return _handle_task("translate", request.text)

@app.post("/reply", response_model=TextResponse)
def reply(request: TextRequest):
    """
    Reply to the provided text using the LLM.
    """
    return _handle_task("reply", request.text)

@app.post("/generateResponseContent", response_model=TextResponse)
def reply(request: TextRequest):
    """
    Generate a reply content in the regional language to the provided text using the LLM.
    """
    return _handle_task("generateReplyConte", request.text)

@app.post("/translateResponse", response_model=TextResponse)
def reply(request: TextRequest):
    """
    Translate the request in the regional language using the LLM.
    """
    return _handle_task("transaltre response in a regional language", request.text)

@app.post("/identifyRequestLanguage", response_model=TextResponse)
def reply(request: TextRequest):
    """
    Identify the refgional language from the Customer.
    """
    return _handle_task("identifyRequestLanguage", request.text)

def _handle_task(task_name: str, user_text: str) -> TextResponse:
    """
    Internal helper to process a task and return a TextResponse.
    """
    try:
        result = process_task(task_name, user_text)
        info = get_provider_info()
        return TextResponse(
            task=result["task"],
            result=result["content"],
            model=info["model"],
            tokens_used=result["tokens_used"]
        )
    except PermissionError as e:
        raise HTTPException(status_code=401, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except EnvironmentError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))