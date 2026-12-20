"""
AI Workbench - Frontend Streamlit App
Connects to FastAPI backend via HTTP.
Architecture: Browser -> Streamlit -> FastAPI -> LLM
"""

import streamlit as st
import requests
import os

st.set_page_config(page_title="AI Workbench", page_icon="🤖", layout="centered")
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.title("🤖 AI Workbench")
st.caption("Powered by LLM - Select a task, enter your text, get results.")

task = st.selectbox("Select a task", 
                    options= ["summarize","rewrite","keypoints","explain","translate","reply"], 
                    format_func=lambda x: x.replace("keypoints"   , "Key Points").title())

text = st.text_area("Input text:", 
                    height=200,
                    placeholder="Enter/Paste your text here...")

if st.button("Run AI", type="primary", disabled=not text.strip()):
    with st.spinner("Processing..."):
            try:
                response = requests.post(f"{BACKEND_URL}/{task}", 
                                         json={"text": text},
                                         timeout=60)
                
                if(response.status_code == 200):
                     data = response.json()
                     st.success(f"✅ Task: {data['task']} | Model: {data['model']} completed successfully!")
                     st.markdown(data['result'])
                     if data.get("tokens_used"):   
                         st.caption(f"Tokens used: {data['tokens_used']}")
                else:
                    st.error(f"Error: {response.status_code} - {response.json().get('detail', 'Unknown error')}")
            except requests.exceptions.RequestException as e:
                st.error(f"Error communicating with backend: {e}")
            except requests.ConnectionError as ce:
                 st.error(f"Connection error: {ce}. Is the backend running at {BACKEND_URL}?")
            except requests.Timeout as te:
                 st.error(f"Request timed out: {te}. The backend LLM may be busy or overloaded..")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")