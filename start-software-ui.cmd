@echo off
setlocal
rem Keep Qt's display context. Use CPU compositing and 2D canvas in WebEngine.
set "QTWEBENGINE_CHROMIUM_FLAGS=%QTWEBENGINE_CHROMIUM_FLAGS% --disable-gpu-compositing --disable-accelerated-2d-canvas"
call "%~dp0start.cmd"
exit /b %errorlevel%
