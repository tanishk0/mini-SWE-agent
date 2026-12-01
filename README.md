# mini-swe-agent

A terminal coding agent using NVIDIA-hosted models and a Docker workspace.

## Setup (PowerShell)

Start Docker Desktop with Linux containers and install Git and Python. Then:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker build -t coding-agent-sandbox .
```

Put your build.nvidia.com key and model in `.env` (see `.env.example`):

```dotenv
NVIDIA_NIM_API_KEY=your_key
MODEL_NAME=nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b
```

## Give the agent a task

```powershell
.\.venv\Scripts\python.exe main.py
```

Enter a local project folder (Enter selects the current folder), or a Git URL,
then describe your task. You can also supply both directly:

```powershell
.\.venv\Scripts\python.exe main.py --repo "C:\Projects\my-app" --task "Find and fix the login bug, then run the relevant tests."
.\.venv\Scripts\python.exe main.py --repo https://github.com/you/my-app.git --workspace .\workspaces\my-app --task "Add a health endpoint."
```

Git URLs are cloned on your computer using your existing Git authentication.
Without `--workspace`, clones go into a new folder under `workspaces/`.
Local folders must already exist. Ordinary folders are automatically initialized
with `git init`; existing files are preserved, and no initial commit is required.

The selected working folder is mounted into Docker at `/workspace/repo`.
Type `y` to approve a command. Approved edits immediately change the files in
that folder, including when the task later fails or is interrupted. Existing
local edits are included in the workspace. Review the result with `git diff`
and `git status`; the runner does not automatically commit or push.

The runner also saves `changes.patch` and `agent.log` in the folder where you
launched it. The patch includes the repository's current changes, including
pre-existing edits, and export does not stage files in your Git index.
The container is removed after the task; your working folder remains.

The sandbox image currently includes Python and Git. Network access inside it
is disabled, so other languages and dependencies must be added to the image
and the image rebuilt before tasks requiring them can run.

Default limits are 30 model rounds and 900 seconds (including approval waits).
Change them with `--max-iterations` and `--max-runtime`.
