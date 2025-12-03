# CONTRIBUTING.md

## 🚨 CRITICAL: Do NOT Commit Large Files

This repository excludes large files from Git to keep the repo lightweight and fast for all contributors.

### ❌ NEVER Commit These Files

```bash
# Model checkpoints (~88 MB each)
*.ckpt
*.pth
*.pt
*.h5

# Dataset files (hundreds of MB)
*.npy
*.npz
datasets/
crude-datasets/

# Logs and outputs
logs/
training_output.log
checkpoints/
```

### ✅ How to Share Trained Models

**Use GitHub Releases instead of Git commits:**

```bash
# 1. Prepare model for release
./scripts/prepare_release.sh

# 2. Upload to GitHub Releases
# Go to: https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases/new
# Upload the generated .tar.gz file (NOT the .ckpt directly)
```

### 🔍 Before Creating a PR

**Check your branch size:**

```bash
# Your .git folder should be < 200 MB
du -sh .git

# If it's > 500 MB, you committed large files!
```

**Check what files you're committing:**

```bash
# See staged files with sizes
git ls-files -s | awk '{print $4}' | xargs ls -lh 2>/dev/null

# Make sure no .ckpt, .npy, or dataset files appear!
```

### 🛠️ Fix: I Accidentally Committed Large Files

If you already committed large files:

```bash
# Option 1: Undo last commit (if not pushed yet)
git reset --soft HEAD~1
git restore --staged <large-file>

# Option 2: Remove from history (if already pushed)
# ⚠️ WARNING: This rewrites history!
git filter-branch --force --index-filter \
  "git rm --cached --ignore-unmatch path/to/large/file" \
  --prune-empty --tag-name-filter cat -- --all

# Force push (coordinate with team first!)
git push origin --force --all
```

### 📋 Development Workflow

1. **Clone repo (lightweight - no large files)**
   ```bash
   git clone https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction.git
   cd bloomberg-stock-trend-prediction
   ```

2. **Install dependencies**
   ```bash
   uv sync
   ```

3. **Download pre-trained model (if needed)**
   ```bash
   # See README.md for download instructions
   # Or download from: https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases
   ```

4. **Work on your feature**
   ```bash
   git checkout -b your-feature-branch
   # Make changes...
   ```

5. **Before committing - VERIFY NO LARGE FILES**
   ```bash
   # Check what you're staging
   git status
   
   # Make sure these are excluded:
   git check-ignore datasets/ src/model/checkpoints/*.ckpt
   # Should show that they're ignored
   
   # Check .git size
   du -sh .git  # Should be ~178 MB
   ```

6. **Commit ONLY code changes**
   ```bash
   git add src/  # Code only
   git add README.md
   git commit -m "feat: your feature description"
   ```

7. **Push and create PR**
   ```bash
   git push origin your-feature-branch
   # Create PR on GitHub
   ```

### 🎯 What CAN You Commit?

✅ **Code files:**
- `*.py` (Python scripts)
- `*.md` (Documentation)
- `*.toml`, `*.txt` (Config files)
- `*.sh` (Shell scripts)

✅ **Small data samples:**
- Test fixtures < 1 MB
- Example outputs for documentation

✅ **Configuration:**
- `.gitignore`, `.gitattributes`
- GitHub Actions workflows
- Editor configs

### 📚 Repository Size Guidelines

| Size | Status | Action |
|------|--------|--------|
| < 50 MB | ✅ Perfect | Keep it up! |
| 50-200 MB | ⚠️ OK | Be cautious |
| 200-500 MB | 🟡 Large | Review what's included |
| > 500 MB | 🔴 Too Large | Remove large files immediately |

**Current repo:** ~178 MB ✅

### 🤝 Questions?

If you're unsure whether a file should be committed:

1. Check the size: `ls -lh your-file`
2. If > 10 MB → **Use GitHub Releases**
3. If < 10 MB → Ask in PR/Slack

### 📖 Resources

- [GitHub Release Documentation](https://docs.github.com/en/repositories/releasing-projects-on-github)
- [Git LFS Guide](https://git-lfs.github.com/) (alternative for large files)
- [.gitignore best practices](https://git-scm.com/docs/gitignore)

---

**Remember:** Keep the repo lean = Fast clones = Happy team! 🚀
