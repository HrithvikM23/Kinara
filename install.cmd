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
if not errorlevel 1 (
    echo [1/4] Rust toolchain found.
    goto :rust_ready
)

echo [1/4] Rust toolchain not found.
where winget >nul 2>&1
if not errorlevel 1 (
    echo   Installing Rustup via winget...
    winget install --id Rustlang.Rustup -e --accept-package-agreements --accept-source-agreements
)
if exist "%USERPROFILE%\.cargo\bin\cargo.exe" (
    set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
    goto :rust_ready
)

echo   Downloading rustup-init.exe (~12 MB)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$req=[Net.HttpWebRequest]::Create('https://win.rustup.rs/x86_64'); $resp=$req.GetResponse(); $tot=$resp.ContentLength; $in=$resp.GetResponseStream(); $fs=[IO.File]::Create('%TEMP%\rustup-init.exe'); $buf=New-Object byte[] 65536; $done=0L; while(($n=$in.Read($buf,0,$buf.Length)) -gt 0){ $fs.Write($buf,0,$n); $done+=$n; if($tot -gt 0){ $pct=[int]($done*100/$tot); Write-Host -NoNewline (\"`r  rustup-init.exe: $([math]::Round($done/1MB,1)) / $([math]::Round($tot/1MB,1)) MB ($pct%%)   \") } }; $fs.Close(); $in.Close(); $resp.Close(); Write-Host ''"
if not exist "%TEMP%\rustup-init.exe" (
    echo ERROR: Failed to download rustup-init.exe.
    pause
    exit /b 1
)
echo   Running Rustup installer...
"%TEMP%\rustup-init.exe" -y --default-toolchain stable
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"

:rust_ready

:: 2. Build Kinara release binary (UI + CLI + DirectML)
echo.
echo [2/4] Building Kinara release binary (cargo build --release)...
cargo build --release
if errorlevel 1 (
    echo.
    echo ERROR: Build failed. If MSVC linker is missing, install Visual Studio C++ Build Tools:
    echo   winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
    pause
    exit /b 1
)

:: 3. Assemble self-contained installation bundle in .\dist\
echo.
echo [3/4] Packaging installation bundle in .\dist\ ...
if not exist "dist" mkdir "dist"
copy /Y "target\release\kinara.exe" "dist\kinara.exe" >nul
if errorlevel 1 (
    echo   WARNING: Could not overwrite dist\kinara.exe - close Kinara if running.
)
if exist "target\release\onnxruntime.dll" copy /Y "target\release\onnxruntime.dll" "dist\onnxruntime.dll" >nul
if exist "assets\dummy.fbx" (
    if not exist "dist\assets" mkdir "dist\assets"
    copy /Y "assets\dummy.fbx" "dist\assets\dummy.fbx" >nul
)
if exist "blender_addon" (
    if not exist "dist\blender_addon" mkdir "dist\blender_addon"
    xcopy /E /I /Y "blender_addon" "dist\blender_addon" >nul
)
if exist "tools" (
    if not exist "dist\tools" mkdir "dist\tools"
    xcopy /E /I /Y "tools" "dist\tools" >nul
)

:: 4. Bundle FFmpeg into .\dist\ (models are downloaded on-demand inside the app)
echo.
if exist "dist\ffmpeg.exe" (
    echo [4/4] FFmpeg already present in .\dist\ffmpeg.exe.
    goto :ffmpeg_done
)
where ffmpeg >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%F in ('where ffmpeg') do (
        echo [4/4] Copying system FFmpeg into .\dist\ffmpeg.exe ...
        copy /Y "%%F" "dist\ffmpeg.exe" >nul
        goto :ffmpeg_done
    )
)
echo [4/4] Downloading static FFmpeg essentials (~85 MB)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$zip='%TEMP%\ffmpeg-kinara.zip'; $req=[Net.HttpWebRequest]::Create('https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip'); $resp=$req.GetResponse(); $tot=$resp.ContentLength; $in=$resp.GetResponseStream(); $fs=[IO.File]::Create($zip); $buf=New-Object byte[] 65536; $done=0L; while(($n=$in.Read($buf,0,$buf.Length)) -gt 0){ $fs.Write($buf,0,$n); $done+=$n; if($tot -gt 0){ $pct=[int]($done*100/$tot); Write-Host -NoNewline (\"`r  ffmpeg-essentials.zip: $([math]::Round($done/1MB,1)) / $([math]::Round($tot/1MB,1)) MB ($pct%%)   \") } }; $fs.Close(); $in.Close(); $resp.Close(); Write-Host ''; Write-Host '  Extracting ffmpeg.exe...'; Expand-Archive -Path $zip -DestinationPath '%TEMP%\ffmpeg-kinara' -Force; $exe=Get-ChildItem '%TEMP%\ffmpeg-kinara' -Recurse -Filter 'ffmpeg.exe' | Select-Object -First 1; if($exe){ Copy-Item $exe.FullName 'dist\ffmpeg.exe' -Force }"

:ffmpeg_done

:: Create one-click launcher
(
    echo @echo off
    echo cd /d "%%~dp0"
    echo set "PATH=%%~dp0;%%PATH%%"
    echo start "" "%%~dp0kinara.exe"
) > "dist\Kinara.cmd"

echo.
echo ==================================================
echo   Installation complete!
echo   Double-click dist\kinara.exe  (or dist\Kinara.cmd)
echo   Note: ONNX models download automatically on first run.
echo ==================================================
echo.
pause
endlocal
