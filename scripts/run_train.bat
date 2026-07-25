@echo off
REM Clean Python env for YOLO training - strip hermes-agent pollution
set PYTHONPATH=
set PATH=D:\Environment\anaconda3\envs\aic2026;D:\Environment\anaconda3\envs\aic2026\Library\bin;D:\Environment\anaconda3\envs\aic2026\Scripts;D:\Environment\anaconda3;%PATH%
call D:\Environment\anaconda3\condabin\conda.bat activate aic2026 2>nul
%*
