@echo off
setlocal EnableDelayedExpansion
title Kinara Installer

echo ==================================================
echo   Kinara 152-Bone MoCap - Barebone Installer
echo ==================================================
echo.

cd /d "%~dp0"

:: 1. Ensure Rust / Cargo toolchain is available
where cargo >nul 2>&1
if errorlevel 1 (
    echo [1/4] Rust toolchain not found. Installing via winget...
    where winget >nul 2>&1
    if not errorlevel 1 (
        winget install --id Rustlang.Rustup -e --accept-package-agreements --accept-source-agreements
    )
    if exist "%USERPROFILE%\.cargo\bin\cargo.exe" (
        set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
    ) else (
        echo [1/4] Downloading rustup-init.exe...
        powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://win.rustup.rs/x86_64' -OutFile '%TEMP%\rustup-init.exe'"
        "%TEMP%\rustup-init.exe" -y --default-toolchain stable
        set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
    )
) else (
    echo [1/4] Rust toolchain found.
)

:: 2. Build Kinara release binary (UI + CLI + DirectML)
echo [2/4] Building Kinara release binary...
cargo build --release
if errorlevel 1 (
    echo.
    echo ERROR: Build failed. If MSVC linker is missing, install Visual Studio C++ Build Tools:
    echo   winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
    pause
    exit /b 1
)

:: 3. Assemble self-contained installation bundle in .\dist\
echo [3/4] Packaging installation bundle in .\dist\ ...
if not exist "dist" mkdir "dist"
copy /Y "target\release\kinara.exe" "dist\kinara.exe" >nul
if exist "target\release\onnxruntime.dll" copy /Y "target\release\onnxruntime.dll" "dist\onnxruntime.dll" >nul
if exist "assets\dummy.fbx" (
    if not exist "dist\assets" mkdir "dist\assets"
    copy /Y "assets\dummy.fbx" "dist\assets\dummy.fbx" >nul
)
if exist "blender_addon" (
    if not exist "dist\blender_addon" mkdir "dist\blender_addon"
    xcopy /E /I /Y "blender_addon" "dist\blender_addon" >nul
)

:: 4. Bundle FFmpeg into .\dist\ (models are downloaded on-demand inside the app)
where ffmpeg >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%F in ('where ffmpeg') do (
        copy /Y "%%F" "dist\ffmpeg.exe" >nul
        goto :ffmpeg_done
    )
)
if not exist "dist\ffmpeg.exe" (
    echo [4/4] Fetching static ffmpeg.exe into .\dist\ ...
    powershell -NoProfile -Command "$zip='%TEMP%\ffmpeg-kinara.zip'; Invoke-WebRequest -Uri 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip' -OutFile $zip; Expand-Archive -Path $zip -DestinationPath '%TEMP%\ffmpeg-kinara' -Force; $exe = Get-ChildItem '%TEMP%\ffmpeg-kinara' -Recurse -Filter 'ffmpeg.exe' | Select-Object -First 1; if ($exe) { Copy-Item $exe.FullName 'dist\ffmpeg.exe' -Force }"
) else (
    echo [4/4] FFmpeg already present in .\dist\.
)
:ffmpeg_done

:: Create one-click launcher
(
    echo @echo off
    echo cd /d "%%~dp0"
    echo set "PATH=%%~dp0;%%PATH%%"
    echo start "" "%%~dp0kinara.exe" ui
) > "dist\Kinara.cmd"

echo.
echo ==================================================
echo   Installation complete!
echo   Run: dist\Kinara.cmd   (or dist\kinara.exe ui)
echo   Note: ONNX models download automatically on first run.
echo ==================================================
endlocal
