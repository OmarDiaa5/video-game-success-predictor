#!/bin/sh
# Run the API in the background and the Streamlit app in the foreground.
uvicorn api.main:app --host 0.0.0.0 --port 8000 &
exec streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
