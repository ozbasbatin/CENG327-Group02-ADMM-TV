# How we work (Group 02)

## 1. One-time setup

```bash
git clone https://github.com/ozbasbatin/CENG327-Group02-ADMM-TV.git
cd CENG327-Group02-ADMM-TV
git config user.name  "Your Name"
git config user.email "the-email-of-your-github-account@example.com"
python -m venv venv && pip install -r requirements.txt
```

**The e-mail must be the one on your GitHub account.** Otherwise your commits are not
linked to your profile and you will not appear in the commit history the instructor checks.

## 2. Ownership

| Member | Files | Report section | Exam question |
|---|---|---|---|
| 1 | `src/admm_tv.py`, PR reviews | Methodology | Q1 – ADMM iterations |
| 2 | `src/data.py`, `run_experiments.py` | Data and Implementation | Q2 – noise model / PSNR |
| 3 | `src/baselines.py`, `src/metrics.py`, `presentation/` | Comparison + Limitations | Q3 – Gaussian vs TV |
| 4 | `src/plots.py`, `results/` | Results and Discussion | Q4 – effect of λ |
| 5 | `README.md`, `report/` (editor), `references.bib` | Abstract, Introduction, Conclusion | Q5 – TV / ROF model |

Do not change a function signature in someone else's file without asking them first.
The signatures in `src/` are our interface contract; `tests/test_contract.py` checks them.

## 3. Daily workflow

```bash
git checkout main && git pull
git checkout -b feature/<your-part>      # e.g. feature/data, feature/plots, docs/intro
# ... work, commit small and often ...
git add <files>
git commit -m "data: add elliptical phantom"
pytest -k <your-module>                   # must pass before a PR
git push -u origin feature/<your-part>
```

Then open a Pull Request to `main` on GitHub. Member 1 reviews and merges it with
**"Create a merge commit"** (not squash), so every individual commit stays in the history.

## 4. Commit messages

`<area>: <what changed>` in English, present tense. Examples:
`admm: add FFT-based u-update`, `plots: residual curves on log scale`,
`report: write introduction`, `tests: check adjoint identity`.

## 5. Never commit

`venv/`, passwords, tokens, `.env` files, large binary files.
