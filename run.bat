@echo off
setlocal

cd /d "%~dp0"

if not exist .venv\Scripts\activate.bat (
    echo Virtual environment was not found. Run setup.bat first.
    exit /b 1
)

call .venv\Scripts\activate.bat
if errorlevel 1 exit /b 1

python -m app.db.migrate
if errorlevel 1 (
    echo Database migration failed. Run setup.bat or check data\logs\app.log.
    exit /b 1
)

rem Honor AISD_HOST / AISD_PORT from .env as well as the environment;
rem the app itself reads .env, so ignoring it here made the documented
rem setting silently ineffective for the listening socket.
if "%AISD_HOST%"=="" if exist .env (
    for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
        if /i "%%A"=="AISD_HOST" set "AISD_HOST=%%B"
    )
)
if "%AISD_HOST%"=="" set "AISD_HOST=127.0.0.1"

if "%AISD_PORT%"=="" if exist .env (
    for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
        if /i "%%A"=="AISD_PORT" set "AISD_PORT=%%B"
    )
)
if "%AISD_PORT%"=="" set "AISD_PORT=8000"

python -m uvicorn app.main:app --host "%AISD_HOST%" --port "%AISD_PORT%"

endlocal
