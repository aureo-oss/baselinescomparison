# How to run your benchmark on GitHub Actions

## Files you need in your repo root
- `benchmark.py`  ← your benchmark script
- `.github/workflows/benchmark.yml`  ← the workflow file from this package

## 1) Put your benchmark code in the repo
Rename your current benchmark file to:

```bash
benchmark.py
```

## 2) Put the workflow file in the repo
Copy:

```bash
.github/workflows/benchmark.yml
```

from this package into your GitHub repo.

## 3) Push to GitHub
```bash
git init
git add .
git commit -m "Add SCRIBE benchmark workflow"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

## 4) Run the workflow
On GitHub:
- Open your repo
- Click **Actions**
- Click **SCRIBE Benchmark Split By Method**
- Click **Run workflow**
- Choose:
  - `seeds = 3` first
  - `steps = 1000` first
- Run it

## 5) After it works, use paper settings
Run again with:
- `seeds = 10`
- `steps = 3000`

## 6) What this workflow does
It runs **6 separate GitHub jobs**, one per method:
- NearestFrontier
- AuctionFrontier
- FrontierTrees
- CrossRank
- HAFE
- SCRIBE

Each job uses your benchmark’s built-in CLI:

```bash
python benchmark.py --seeds N --steps T --methods METHOD_NAME
```

So you do **not** need to rewrite the benchmark right now.

## 7) How to download results
When the workflow finishes:
- Open the workflow run
- Scroll to **Artifacts**
- Download each method’s `.txt` output

## 8) If one method still takes too long
Then the next step is splitting by map family or by seed chunks.
But do method-splitting first because it uses your existing code directly.
