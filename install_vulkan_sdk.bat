@echo off
REM install_vulkan_sdk.bat — download and install Vulkan SDK for llama.cpp GPU support

cd /D D:\Temp
if not exist VulkanSDK-Installer.exe (
    powershell -Command "Invoke-WebRequest -Uri https://sdk.lunarg.com/sdk/download/1.3.290.0/windows/VulkanSDK-1.3.290.0-Installer.exe -OutFile D:\Temp\VulkanSDK-Installer.exe"
)

D:\Temp\VulkanSDK-Installer.exe --al --da --confirm-command install --root D:\VulkanSDK

pause
