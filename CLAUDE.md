# CLAUDE.md

## Git workflow

- Do not commit changes. The user always reviews the diffs of changed files first.
- Before changing any files, check `git status`. If there are unstaged changes (including untracked files), stage them first.
- Leave your own changes unstaged, so that `git diff` shows only what you just changed.
