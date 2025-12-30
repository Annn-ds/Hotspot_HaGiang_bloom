# 🚀 Git Setup & Push to GitHub

## Quick Setup Guide for `Hyperspectral_Flower_Blooming` Repository

This guide helps you initialize Git, commit your code, and push to GitHub.

---

## 📋 Prerequisites

1. **Git installed**: Download from https://git-scm.com/
2. **GitHub account**: Sign up at https://github.com
3. **Repository created**: https://github.com/Noiceboi/Hyperspectral_Flower_Blooming

---

## 🔧 Step 1: Initialize Git Repository

```bash
cd D:\Neural_Nova_2

# Initialize git
git init

# Check status
git status
```

---

## 📝 Step 2: Configure Git (First time only)

```bash
# Set your name
git config --global user.name "Thiên Ân"

# Set your email (must match GitHub email)
git config --global user.email "thienan1010@gmail.com"

# Verify configuration
git config --list
```

---

## 📦 Step 3: Stage Files for Commit

```bash
# Add all files (respects .gitignore)
git add .

# Or add specific files
git add README.md
git add requirements.txt
git add setup.py
git add src/
git add scripts/
git add configs/

# Check what will be committed
git status
```

---

## 💾 Step 4: Create Initial Commit

```bash
# Commit with message
git commit -m "Initial commit: U-Net flower detection pipeline"

# Or with detailed message
git commit -m "feat: Initial commit - Model 1 only pipeline

- U-Net architecture with ResNet34 encoder
- 7-channel hyperspectral input (RGB, NIR, NDVI, EVI, SAVI)
- Data augmentation pipeline (6 → 66 samples)
- Achieved IoU=0.98, Dice=0.99
- Leaflet-based visualization
- GEE integration for Sentinel-2 download
- Complete training and inference scripts"
```

---

## 🌐 Step 5: Connect to GitHub Remote

```bash
# Add remote repository
git remote add origin https://github.com/Noiceboi/Hyperspectral_Flower_Blooming.git

# Verify remote
git remote -v
```

---

## ⬆️ Step 6: Push to GitHub

```bash
# Rename branch to main (if needed)
git branch -M main

# Push to GitHub
git push -u origin main

# Enter GitHub credentials when prompted
# For HTTPS: username + Personal Access Token (not password)
# For SSH: Setup SSH key first
```

---

## 🔐 Authentication Options

### Option A: HTTPS with Personal Access Token (PAT)

1. Go to GitHub Settings → Developer settings → Personal access tokens
2. Generate new token (classic) with `repo` scope
3. Copy token (you won't see it again!)
4. Use token as password when pushing:
   - Username: `Noiceboi`
   - Password: `<your-token-here>`

### Option B: SSH Key (Recommended)

```bash
# Generate SSH key
ssh-keygen -t ed25519 -C "thienan1010@gmail.com"

# Copy public key
cat ~/.ssh/id_ed25519.pub

# Add to GitHub: Settings → SSH and GPG keys → New SSH key

# Change remote to SSH
git remote set-url origin git@github.com:Noiceboi/Hyperspectral_Flower_Blooming.git

# Push
git push -u origin main
```

---

## 📊 Verify Upload

```bash
# Check remote status
git remote show origin

# View commit history
git log --oneline

# View branch info
git branch -vv
```

Visit your repo: https://github.com/Noiceboi/Hyperspectral_Flower_Blooming

---

## 🔄 Subsequent Updates

After initial push, for future changes:

```bash
# Check what changed
git status

# Stage changes
git add <modified-files>
# or
git add .

# Commit
git commit -m "fix: your commit message"

# Push
git push origin main
```

---

## 📝 Commit Message Conventions

Use semantic commit messages:

```
feat: Add new feature
fix: Bug fix
docs: Documentation changes
style: Code formatting (no logic change)
refactor: Code refactoring
test: Add/update tests
chore: Maintenance tasks
```

Examples:
```bash
git commit -m "feat: Add multi-temporal analysis support"
git commit -m "fix: Resolve CUDA out of memory issue"
git commit -m "docs: Update installation guide with GPU requirements"
git commit -m "refactor: Optimize tile processing pipeline"
```

---

## 🗂️ What's Included in Repository

### ✅ Files Committed to Git:

```
✅ README.md                    # Main documentation
✅ LICENSE                      # MIT License
✅ .gitignore                   # Git ignore rules
✅ requirements.txt             # Dependencies
✅ setup.py                     # Package setup
✅ src/                         # Source code
✅ scripts/                     # Executable scripts
✅ configs/                     # Configuration files
✅ notebooks/                   # Jupyter notebooks
✅ docs/                        # Documentation
✅ run_pipeline.py              # Main inference script
```

### ❌ Files Excluded (.gitignore):

```
❌ data/raw/                    # Large satellite images
❌ data/processed/training/     # Training data (too large)
❌ models/checkpoints/*.pt      # Model files (use Git LFS or releases)
❌ outputs/geojson/*.geojson    # Generated outputs
❌ __pycache__/                 # Python cache
❌ .env                         # Credentials (NEVER commit!)
❌ *.log                        # Log files
```

---

## 📦 Handling Large Files

### Option 1: Git LFS (Large File Storage)

For model files (best.pt = 93.4MB):

```bash
# Install Git LFS
git lfs install

# Track .pt files
git lfs track "*.pt"
git lfs track "models/checkpoints/*.pt"

# Commit .gitattributes
git add .gitattributes
git commit -m "chore: Setup Git LFS for model files"

# Now add and commit model files
git add models/checkpoints/best.pt
git commit -m "feat: Add trained U-Net model (IoU=0.98)"
git push origin main
```

### Option 2: GitHub Releases (Recommended)

1. Go to repository → Releases → Draft a new release
2. Create tag (e.g., `v1.0.0`)
3. Upload `best.pt` as release asset
4. Users download from releases page

---

## 🚨 Troubleshooting

### Error: "Permission denied (publickey)"
```bash
# Use HTTPS instead of SSH
git remote set-url origin https://github.com/Noiceboi/Hyperspectral_Flower_Blooming.git
```

### Error: "Repository not found"
```bash
# Check remote URL
git remote -v

# Update if wrong
git remote set-url origin https://github.com/Noiceboi/Hyperspectral_Flower_Blooming.git
```

### Error: "Large file detected"
```bash
# File too large (>100MB)
# Use Git LFS or upload to releases

# Or remove from git history
git rm --cached <large-file>
git commit --amend
```

### Error: "Credentials required"
```bash
# Use Personal Access Token instead of password
# Generate at: https://github.com/settings/tokens
```

---

## 🎉 Complete Command Sequence

Copy-paste this entire sequence:

```bash
# Navigate to project
cd D:\Neural_Nova_2

# Initialize and configure
git init
git config user.name "Thiên Ân"
git config user.email "thienan1010@gmail.com"

# Stage and commit
git add .
git commit -m "Initial commit: U-Net flower detection pipeline

- U-Net architecture with ResNet34 encoder (IoU=0.98)
- 7-channel hyperspectral Sentinel-2 processing
- Data augmentation pipeline (6 → 66 samples)
- GEE integration for satellite data download
- Interactive Leaflet visualization
- Complete training and inference scripts"

# Connect to GitHub
git remote add origin https://github.com/Noiceboi/Hyperspectral_Flower_Blooming.git
git branch -M main

# Push
git push -u origin main
```

---

## ✅ Verification Checklist

After pushing, verify:

- [ ] Repository visible at GitHub URL
- [ ] README.md renders correctly
- [ ] All folders present (src/, scripts/, configs/, etc.)
- [ ] .gitignore working (no data/ or models/checkpoints/ files)
- [ ] LICENSE file present
- [ ] requirements.txt accessible
- [ ] setup.py present

---

## 📧 Need Help?

- GitHub Docs: https://docs.github.com/
- Git Docs: https://git-scm.com/doc
- Contact: thienan1010@gmail.com

---

**🎊 Congratulations! Your research code is now on GitHub!**
