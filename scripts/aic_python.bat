@echo off
REM Run Python with clean env (strip hermes-agent PYTHONPATH pollution)
set PYTHONPATH=
set PATH=D:\Environment\anaconda3\envs\aic2026;D:\Environment\anaconda3\envs\aic2026\Library\bin;D:\Environment\anaconda3\envs\aic2026\Scripts;D:\Environment\anaconda3;%PATH%
D:\Environment\anaconda3\envs\aic2026\python.exe %*
