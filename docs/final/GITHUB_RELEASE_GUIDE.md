# Aegis Quantum AI — GitHub Release Guide

This document provides exact manual Git commands to initialize, commit, and push the repository to GitHub.

## Manual Release Commands

```bash
# 1. Initialize git repository if not already done
git init

# 2. Add remote repository URL (replace with actual repository URL)
git remote add origin https://github.com/YOUR_USERNAME/Aegis_Quantum_AI.git

# 3. Check status
git status

# 4. Stage all files
git add .

# 5. Commit release
git commit -m "feat(release): Aegis Quantum AI v1.0.0 — Final Academic & Research Release"

# 6. Push to main branch
git branch -M main
git push -u origin main
```

## Verification Checklist
- Verify `.gitignore` excludes `__pycache__`, `.pytest_cache`, `.env`, and local dataset caches.
- Confirm `CITATION.cff` and `README.md` display correctly on GitHub.
- Verify 1,223 unit tests pass cleanly before pushing.
