# Project Constraints (`jieqi-live-assistant`)

## Repository & Remote Sync Policy (Mandatory)

1. **Single Source of Truth**: This project is maintained exclusively in the standalone repository `https://github.com/feiniao87968492/jieqi-live-assistant.git` (`origin`).
2. **Commit and Push After Every Change**: After completing any code, documentation, or configuration modification in this repository, you MUST:
   - Inspect `git status` and `git diff` to verify only intended tracked files are modified and no ignored/local runtime artifacts (`configs/runtime.local.json`, `data/live_sessions/`, logs, secrets, temporary files) are staged.
   - Run relevant verification/tests for code changes before committing.
   - Create a clear commit (`git commit`) describing the change.
   - Push the commit to the remote repository (`git push origin <current-branch>`, normally `main`) before concluding the task.
3. **No Silent Skip**: If pushing to the remote repository fails (e.g., network, auth, or divergence), report the exact error and stop rather than treating the task as fully synced.
