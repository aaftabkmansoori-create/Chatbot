"""
FAQ Chatbot - Main Entry Point
Run with:
    streamlit run streamlit_app.py
or:
    python main.py
"""
import os
import sys

if __name__ == "__main__":
    import subprocess
    app_path = os.path.join(os.path.dirname(__file__), "streamlit_app.py")
    subprocess.run([sys.executable, "-m", "streamlit", "run", app_path])
else:
    from streamlit_app import *
