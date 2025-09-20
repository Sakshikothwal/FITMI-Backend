@echo off
echo Starting FITMI Virtual Try-On Backend Server...
echo.
echo The server will be available at:
echo - Frontend: http://localhost:8001/app
echo - API Documentation: http://localhost:8001/docs
echo - Health Check: http://localhost:8001/health
echo.
echo Press Ctrl+C to stop the server
echo.

python api_server.py

pause
