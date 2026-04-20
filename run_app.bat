@echo off
REM Start the apple bbox labeler web app on port 8765.
set PY=C:\Users\Faheem\AppData\Local\Programs\Python\Python310\python.exe
%PY% -m uvicorn app.main:app --host 127.0.0.1 --port 8765
