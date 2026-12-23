@echo off
setlocal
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
    goto :rust_missing
)
echo   Running Rustup installer...
"%TEMP%\rustup-init.exe" -y --default-toolchain stable
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"

:rust_ready
where cargo >nul 2>&1
if not errorlevel 1 goto :cargo_ok

:rust_missing
echo.
echo ERROR: Rust/Cargo is not installed and automatic setup could not complete.
echo Here's what you can do:
echo   1. Install Rust from https://rustup.rs/ (or run: winget install Rustlang.Rustup)
echo   2. Install Visual Studio C++ Build Tools: https://visualstudio.microsoft.com/visual-cpp-build-tools/
echo   3. Open a new terminal and re-run install.cmd
pause
endlocal
exit /b 1

:cargo_ok

:: 2. Build Kinara release binary (UI + CLI + DirectML)
echo.
echo [2/4] Building Kinara release binary (cargo build --release --locked)...
cargo build --release --locked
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
if not exist "dist" mkdir "dist" || goto :package_failed
copy /Y "target\release\kinara.exe" "dist\kinara.exe" >nul || goto :package_failed
for %%D in (onnxruntime.dll onnxruntime_providers_shared.dll DirectML.dll) do (
    if exist "target\release\%%D" (
        copy /Y "target\release\%%D" "dist\%%D" >nul || goto :package_failed
    )
)
if exist "assets\dummy.fbx" (
    if not exist "dist\assets" mkdir "dist\assets" || goto :package_failed
    copy /Y "assets\dummy.fbx" "dist\assets\dummy.fbx" >nul || goto :package_failed
)
if exist "blender_addon" (
    if not exist "dist\blender_addon" mkdir "dist\blender_addon" || goto :package_failed
    xcopy /E /I /Y "blender_addon" "dist\blender_addon" >nul || goto :package_failed
)
if exist "tools" (
    if not exist "dist\tools" mkdir "dist\tools" || goto :package_failed
    xcopy /E /I /Y "tools" "dist\tools" >nul || goto :package_failed
)
if exist "requirements-hmr.txt" (
    copy /Y "requirements-hmr.txt" "dist\requirements-hmr.txt" >nul || goto :package_failed
)

:: 4. Bundle FFmpeg into .\dist\ (models are downloaded on-demand inside the app)
echo.
if exist "dist\ffmpeg.exe" (
    "dist\ffmpeg.exe" -version >nul 2>&1
    if not errorlevel 1 (
        echo [4/4] FFmpeg already usable in .\dist\ffmpeg.exe.
        goto :ffmpeg_done
    )
    echo [4/4] Bundled FFmpeg did not start. Replacing it with the static build.
) else (
    ffmpeg -version >nul 2>&1
    if not errorlevel 1 (
        for /f "delims=" %%F in ('where ffmpeg') do (
            echo [4/4] Copying system FFmpeg into .\dist\ffmpeg.exe ...
            copy /Y "%%F" "dist\ffmpeg.exe" >nul || goto :package_failed
            goto :ffmpeg_done
        )
    )
)
echo [4/4] Downloading static FFmpeg essentials (~85 MB)...
powershell -NoProfile -Command "$ErrorActionPreference='Stop'; $dir=Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString()); New-Item -ItemType Directory -Path $dir | Out-Null; try { $zip=Join-Path $dir 'ffmpeg.zip'; Invoke-WebRequest -UseBasicParsing -Uri 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip' -OutFile $zip; $out=Join-Path $dir 'extract'; Expand-Archive -LiteralPath $zip -DestinationPath $out; $exe=Get-ChildItem $out -Recurse -Filter 'ffmpeg.exe' -File | Select-Object -First 1; if(-not $exe){ throw 'Archive did not contain ffmpeg.exe' }; Copy-Item -LiteralPath $exe.FullName -Destination 'dist\ffmpeg.exe' -Force } finally { Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue }" || goto :package_failed

:ffmpeg_done

:: 5. Optional Python HMR environment (venv-base via requirements-hmr.txt)
echo.
if exist "venv-base\Scripts\python.exe" (
    echo [5/5] Python HMR environment already present in .\venv-base.
    goto :hmr_done
)
set "INSTALL_HMR="
if /I "%~1"=="--with-hmr" set "INSTALL_HMR=Y"
if not defined INSTALL_HMR (
    set /p "INSTALL_HMR=Install optional Python HMR dependencies into venv-base? [y/N]: "
)
if /I not "%INSTALL_HMR%"=="Y" (
    echo [5/5] Skipping optional Python HMR setup. Run "dist\kinara.exe setup-hmr" later if needed.
    goto :hmr_done
)
where python >nul 2>&1
if errorlevel 1 (
    echo   Python not found on PATH; attempting winget install Python.Python.3.11...
    where winget >nul 2>&1 && winget install --id Python.Python.3.11 -e --accept-package-agreements --accept-source-agreements
    for /d %%P in ("%LocalAppData%\Programs\Python\Python3*") do (
        if exist "%%~fP\python.exe" set "PATH=%%~fP;%%~fP\Scripts;%PATH%"
    )
)
where python >nul 2>&1
if errorlevel 1 (
    echo.
    echo Python is not installed ^(or not on PATH^).
    echo Here's what you can do:
    echo   1. Install Python 3.10+ from https://www.python.org/downloads/ ^(check "Add Python to PATH"^)
    echo      or run: winget install Python.Python.3.11
    echo   2. Open a new terminal and run: dist\kinara.exe setup-hmr
    echo   3. Or set KINARA_PYTHON to your Python executable before launching Kinara.
    echo Native ONNX backends ^(RTMPose / MediaPipe^) still work without Python.
    goto :hmr_done
)
echo [5/5] Provisioning venv-base via kinara setup-hmr...
"dist\kinara.exe" setup-hmr --venv "venv-base"
if errorlevel 1 (
    echo   WARNING: Optional HMR setup did not complete. Native ONNX backends still work normally.
)
:hmr_done

:: Create one-click launcher
(
    echo @echo off
    echo cd /d "%%~dp0"
    echo set "PATH=%%~dp0;%%PATH%%"
    echo start "" "%%~dp0kinara.exe"
) > "dist\Kinara.cmd" || goto :package_failed

echo.
echo ==================================================
echo   Installation complete!
echo   Double-click dist\kinara.exe  (or dist\Kinara.cmd)
echo   Note: ONNX models download automatically on first run.
echo ==================================================
echo.
pause
endlocal
exit /b 0

:package_failed
echo ERROR: Could not assemble the Kinara bundle. Check disk space and close any running dist executables.
pause
endlocal
exit /b 1
