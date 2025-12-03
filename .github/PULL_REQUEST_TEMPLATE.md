## Description
<!-- Describe your changes in detail -->

## Type of change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Refactoring
- [ ] Performance improvement

## Checklist

### ⚠️ IMPORTANT - Large Files
- [ ] I have NOT committed any large files (checkpoints, datasets, logs)
- [ ] I verified `.gitignore` excludes: `*.ckpt`, `*.npy`, `datasets/`, `checkpoints/`, `logs/`
- [ ] If I trained a model, I used GitHub Releases to share it (not Git)

### Code Quality
- [ ] My code follows the project's style guidelines
- [ ] I have performed a self-review of my code
- [ ] I have commented my code, particularly in hard-to-understand areas
- [ ] My changes generate no new warnings

### Testing
- [ ] I have tested my changes locally
- [ ] I have added tests that prove my fix is effective or that my feature works

### Documentation
- [ ] I have updated the README.md if needed
- [ ] I have updated the CHANGELOG.md if needed

## Branch Size Check

Run before creating PR:
```bash
# Check branch size
du -sh .git

# Should be < 200 MB
# If larger, you likely committed large files by mistake
```

## Screenshots (if applicable)
<!-- Add screenshots here -->

## Additional Notes
<!-- Any additional information -->

---

**Remember:** 
- 🚫 Never commit: `*.ckpt`, `*.npy`, `datasets/`, `logs/`
- ✅ Share models via: [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases)
- 📦 Use script: `./scripts/prepare_release.sh` to prepare model releases
