#!/bin/zsh
# HearForMe demosunu başlatır: http://127.0.0.1:7860  (durdurmak için Ctrl+C)
cd "${0:A:h}" && exec .venv/bin/python -u HearForMe/app/app.py
