@echo off
setlocal EnableExtensions DisableDelayedExpansion

title Callisto6 Launcher - NVIDIA 8 GB VRAM / 16 GB RAM Tuned

set "REPO_DIR=%~dp0"
set "VICTORY_EXE=%REPO_DIR%target\release\victory.exe"
if not exist "%VICTORY_EXE%" set "VICTORY_EXE=%REPO_DIR%victory.exe"

if not defined VICTORY_CACHE_DIR set "VICTORY_CACHE_DIR=%LOCALAPPDATA%\Callisto6\cache"
if not defined VICTORY_DATA_DIR set "VICTORY_DATA_DIR=%LOCALAPPDATA%\Callisto6\data"

if not exist "%VICTORY_EXE%" (
    echo [ERROR] victory.exe not found at "%VICTORY_EXE%".
    echo         Build it first with: cargo build --release --locked -p victory
    pause
    exit /b 2
)

rem Locate user-supplied Xbox dump (no game files are included in this repo)
if not defined VICTORY_GAME_DIR (
    if exist "%REPO_DIR%..\GTA6.Xbox.v1.0.2.1\game_scarlett_master.exe" (
        set "VICTORY_GAME_DIR=%REPO_DIR%..\GTA6.Xbox.v1.0.2.1"
    )
)
if not defined VICTORY_GAME_DIR (
    echo [SETUP] VICTORY_GAME_DIR is not set.
    echo         Enter the full path to your own Xbox dump folder containing game_scarlett_master.exe:
    set /p "VICTORY_GAME_DIR=> "
)
set "VICTORY_GAME_DIR=%VICTORY_GAME_DIR:"=%"
if not exist "%VICTORY_GAME_DIR%\game_scarlett_master.exe" (
    echo [ERROR] game_scarlett_master.exe not found in "%VICTORY_GAME_DIR%".
    echo         Set VICTORY_GAME_DIR to your own complete Xbox dump folder.
    pause
    exit /b 2
)

rem NVIDIA 8 GB VRAM + 16 GB RAM tuned defaults (verified on RTX 4060 Laptop 8 GB):
rem - VICTORY_LEVELS_ON_DEMAND=0 + VICTORY_MAX_TEX_DIM=1024 caps only BC1-BC7 3D
rem   world textures while keeping all UI/font/text atlases at full native resolution.
rem - VICTORY_FPS_CAP=0 uncaps the title's 30 FPS SetFrameIntervalX lock (set 60/120 to cap).
if not defined VICTORY_LEVELS_ON_DEMAND set "VICTORY_LEVELS_ON_DEMAND=0"
if not defined VICTORY_MAX_TEX_DIM set "VICTORY_MAX_TEX_DIM=1024"
if not defined VICTORY_CARD_BUFFERS_MIN_KB set "VICTORY_CARD_BUFFERS_MIN_KB=64"
if not defined VICTORY_FPS_CAP set "VICTORY_FPS_CAP=0"
if not defined VICTORY_LOG set "VICTORY_LOG=warn"

set "LAUNCH_MODE="
set "PREWARM_ONLY=0"

rem Optional CLI arguments:
rem   Play-Callisto6.cmd [non-rt|rt|safe|deep-warm] [512|1024|2048|0] [--prewarm-only]
for %%A in (%*) do (
    if /i "%%~A"=="non-rt" set "LAUNCH_MODE=non-rt"
    if /i "%%~A"=="nort" set "LAUNCH_MODE=non-rt"
    if /i "%%~A"=="1" set "LAUNCH_MODE=non-rt"
    if /i "%%~A"=="rt" set "LAUNCH_MODE=rt"
    if /i "%%~A"=="2" set "LAUNCH_MODE=rt"
    if /i "%%~A"=="safe" set "LAUNCH_MODE=safe"
    if /i "%%~A"=="3" set "LAUNCH_MODE=safe"
    if /i "%%~A"=="deep-warm" set "LAUNCH_MODE=deep-warm"
    if /i "%%~A"=="4" set "LAUNCH_MODE=deep-warm"
    if /i "%%~A"=="512" set "VICTORY_MAX_TEX_DIM=512"
    if /i "%%~A"=="1024" set "VICTORY_MAX_TEX_DIM=1024"
    if /i "%%~A"=="2048" set "VICTORY_MAX_TEX_DIM=2048"
    if /i "%%~A"=="0" set "VICTORY_MAX_TEX_DIM=0"
    if /i "%%~A"=="--prewarm-only" set "PREWARM_ONLY=1"
)

if not defined LAUNCH_MODE (
    echo ============================================================================
    echo   Callisto6 Launcher  ^|  NVIDIA 8 GB VRAM + 16 GB RAM Tuned
    echo ============================================================================
    echo.
    echo   Choose your graphics mode:
    echo.
    echo     [1] WITHOUT Ray Tracing ^(Non-RT - Recommended, Best FPS + Ambient GI^)
    echo     [2] WITH Ray Tracing    ^(RT / BVH - Experimental, Heavier on 8 GB GPU^)
    echo     [3] Safe Mode           ^(Non-RT, Conservative Compatibility^)
    echo     [4] Deep Pre-Warm       ^(Pre-compile +3,000 extra room/scene pipelines^)
    echo     [Q] Quit
    echo.
    echo   Note: Mandatory shader ^& GPU pipeline pre-warming runs automatically
    echo         before every launch to prevent stutter and missing shaders.
    echo.
    choice /c 1234Q /n /m "Select option [1-4, Q]: "
    if errorlevel 5 exit /b 0
    if errorlevel 4 set "LAUNCH_MODE=deep-warm"
    if errorlevel 3 if not defined LAUNCH_MODE set "LAUNCH_MODE=safe"
    if errorlevel 2 if not defined LAUNCH_MODE set "LAUNCH_MODE=rt"
    if errorlevel 1 if not defined LAUNCH_MODE set "LAUNCH_MODE=non-rt"
)

if /i "%LAUNCH_MODE%"=="deep-warm" (
    echo.
    echo [Deep Pre-Warm] Compiling +3,000 additional room/scene pipelines into GPU cache...
    echo   ^(Safe to press Ctrl+C anytime; progress is saved automatically.^)
    echo.
    "%VICTORY_EXE%" warm --limit 3000 --jobs 6
    echo.
    echo [DONE] Deep pre-warm finished. Run Play-Callisto6.cmd again to play!
    pause
    exit /b %errorlevel%
)

if /i "%LAUNCH_MODE%"=="rt" (
    set "MODE_LABEL=WITH Ray Tracing (RT / BVH - Experimental)"
    set "VICTORY_BVH_BUILDER=1"
    set "VICTORY_SKIP_RT_PASSES=0"
    set "VICTORY_SKIP_DEAD_RT=0"
    set "VICTORY_AMBIENT=0"
    set "VICTORY_AMBIENT_AIR=0"
    if not defined VICTORY_MEMORY_CARD_MB set "VICTORY_MEMORY_CARD_MB=1024"
    if not defined VICTORY_LAZY_GPU set "VICTORY_LAZY_GPU=1"
    if not defined VICTORY_LAZY_ZERO_COMPARE set "VICTORY_LAZY_ZERO_COMPARE=1"
    if not defined VICTORY_UMA_ZEROCOPY set "VICTORY_UMA_ZEROCOPY=1"
    if not defined VICTORY_SUBPAGE_GUARDS set "VICTORY_SUBPAGE_GUARDS=1"
    if not defined VICTORY_SEND_CHANGED_CLEAN set "VICTORY_SEND_CHANGED_CLEAN=1"
    if not defined VICTORY_NO_GPU_WATCHDOG set "VICTORY_NO_GPU_WATCHDOG=1"
    if not defined VICTORY_COMMIT_SECTIONS_MB set "VICTORY_COMMIT_SECTIONS_MB=0"
    if not defined VICTORY_FRAMEGEN set "VICTORY_FRAMEGEN=3"
    if not defined VICTORY_CAS set "VICTORY_CAS=0.55"
    if not defined VICTORY_DISPLAY_MODE set "VICTORY_DISPLAY_MODE=1920x1080"
    if not defined VICTORY_INPLACE set "VICTORY_INPLACE=0"
) else if /i "%LAUNCH_MODE%"=="safe" (
    set "MODE_LABEL=Safe Mode (Non-RT, Conservative)"
    set "VICTORY_BVH_BUILDER=0"
    set "VICTORY_SKIP_RT_PASSES=0"
    set "VICTORY_SKIP_DEAD_RT=0"
    set "VICTORY_AMBIENT=1.0"
    set "VICTORY_AMBIENT_AIR=1.5"
    set "VICTORY_AMBIENT_FLOOR=0.08"
    set "VICTORY_LAZY_GPU=0"
    set "VICTORY_LAZY_ZERO_COMPARE=0"
    set "VICTORY_UMA_ZEROCOPY=0"
    set "VICTORY_SUBPAGE_GUARDS=0"
    set "VICTORY_SEND_CHANGED_CLEAN=0"
    set "VICTORY_COMMIT_SECTIONS_MB=0"
    set "VICTORY_FRAMEGEN=0"
    if not defined VICTORY_NO_GPU_WATCHDOG set "VICTORY_NO_GPU_WATCHDOG=1"
    set "VICTORY_INPLACE=0"
    set "VICTORY_THIN=0"
    set "VICTORY_JOIN_PARTS=1"
    set "VICTORY_UPLOAD_AHEAD=0"
    set "VICTORY_UNDER_WIDE=0"
    set "VICTORY_LAND_ECHO=0"
) else (
    set "LAUNCH_MODE=non-rt"
    set "MODE_LABEL=WITHOUT Ray Tracing (Non-RT - Best FPS + Hardware UMA & Lazy VRAM)"
    set "VICTORY_BVH_BUILDER=0"
    set "VICTORY_SKIP_RT_PASSES=0"
    if not defined VICTORY_SKIP_DEAD_RT set "VICTORY_SKIP_DEAD_RT=1"
    set "VICTORY_AMBIENT=1.0"
    set "VICTORY_AMBIENT_AIR=1.5"
    if not defined VICTORY_AMBIENT_FLOOR set "VICTORY_AMBIENT_FLOOR=0.08"
    if not defined VICTORY_LAZY_GPU set "VICTORY_LAZY_GPU=1"
    if not defined VICTORY_LAZY_ZERO_COMPARE set "VICTORY_LAZY_ZERO_COMPARE=1"
    if not defined VICTORY_UMA_ZEROCOPY set "VICTORY_UMA_ZEROCOPY=1"
    if not defined VICTORY_SUBPAGE_GUARDS set "VICTORY_SUBPAGE_GUARDS=1"
    if not defined VICTORY_SEND_CHANGED_CLEAN set "VICTORY_SEND_CHANGED_CLEAN=1"
    if not defined VICTORY_NO_GPU_WATCHDOG set "VICTORY_NO_GPU_WATCHDOG=1"
    if not defined VICTORY_COMMIT_SECTIONS_MB set "VICTORY_COMMIT_SECTIONS_MB=0"
    if not defined VICTORY_FRAMEGEN set "VICTORY_FRAMEGEN=3"
    if not defined VICTORY_CAS set "VICTORY_CAS=0.55"
    if not defined VICTORY_DISPLAY_MODE set "VICTORY_DISPLAY_MODE=1920x1080"
    if not defined VICTORY_INPLACE set "VICTORY_INPLACE=0"
)

set "FPS_LABEL=Uncapped"
if not "%VICTORY_FPS_CAP%"=="0" set "FPS_LABEL=%VICTORY_FPS_CAP% FPS"

echo.
echo ============================================================================
echo   Mode            : %MODE_LABEL%
echo   Frame Rate Cap  : %FPS_LABEL% ^(VICTORY_FPS_CAP=%VICTORY_FPS_CAP%^)
echo   Max 3D Tex Dim  : %VICTORY_MAX_TEX_DIM%px ^(UI/Text/Fonts: Full Native Resolution^)
echo   Cache Folder    : %VICTORY_CACHE_DIR%
echo ============================================================================
echo.

echo [1/3] Pre-warming DXIL shader cache ^(mandatory^)...
if exist "%VICTORY_GAME_DIR%\shaders.rpf" (
    "%VICTORY_EXE%" shaders --jobs 12 "%VICTORY_GAME_DIR%\shaders.rpf" "%VICTORY_GAME_DIR%\XboxBvhBuilder.dll" "%VICTORY_GAME_DIR%\amd_fidelityfx_upscaler_xbox.dll" "%VICTORY_GAME_DIR%\game_scarlett_master.exe"
) else (
    "%VICTORY_EXE%" shaders --jobs 12
)
set "rc=%errorlevel%"
if not "%rc%"=="0" (
    echo.
    echo [ERROR] Shader pre-warming failed with exit code %rc%.
    pause
    exit /b %rc%
)

echo.
echo [2/3] Pre-warming GPU pipeline cache ^(mandatory^)...
"%VICTORY_EXE%" warm --used --jobs 6
set "rc=%errorlevel%"
if not "%rc%"=="0" (
    echo [WARN] Pipeline pre-warming exited with code %rc%; continuing to launch...
)

if "%PREWARM_ONLY%"=="1" (
    echo.
    echo [DONE] Mandatory pre-warm finished cleanly ^(--prewarm-only^).
    exit /b 0
)

echo.
echo [3/3] Launching ^(%MODE_LABEL%^)...
echo   Controls: Click inside game window to lock mouse ^(Camera + LMB=RT/Shoot, RMB=LT/Aim^)
echo             Press F8 or Alt+Tab anytime to release cursor.
echo             Keys: WASD=Move ^| Enter=A ^| Backspace=B ^| X/Y ^| Q/E=LB/RB ^| Esc=Menu
echo.
call "%REPO_DIR%Play-VIctory.cmd" pareto-residency
set "rc=%errorlevel%"
if not "%rc%"=="0" (
    echo.
    echo Callisto6 exited with code %rc%.
    pause
)
exit /b %rc%
