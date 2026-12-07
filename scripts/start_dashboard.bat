@echo off
rem Starts the portstudy dashboard against the WSL dry-run book.
rem Close this window to stop the dashboard.
wsl -d Ubuntu -e bash -lc "cd ~/pm && exec .venv/bin/python scripts/dashboard.py --port 8000 --data-dir /home/ctsc/pm/data_dryrun"
pause
