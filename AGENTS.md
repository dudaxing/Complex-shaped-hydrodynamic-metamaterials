# Repository Workflow Rules

## Automatic GitHub Sync on Code Updates

- **Remote Repository**: `origin` → `https://github.com/dudaxing/Complex-shaped-hydrodynamic-metamaterials.git` (default branch: `main`).
- **Auto-Commit & Auto-Push**: Whenever you finish updating code, documentation, data, or generated figures in this repository and verify the changes, automatically:
  1. Check `git status` and review modified/untracked files (respect `.gitignore`; never commit `*.pdf`, `__pycache__/`, temporary scratch files, or credentials).
  2. Stage the intended changes with `git add`.
  3. Commit with a clear, concise commit message describing the update.
  4. Push to GitHub via `git push origin main` (pull/rebase first if the remote has newer commits) and verify the push succeeded.
- Report the commit hash and push status in your final response.
