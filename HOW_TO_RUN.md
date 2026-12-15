# How to run ReviewGuard (quick guide)

ReviewGuard is a fake review detector with a website. Follow these steps on a Windows computer.

## 1. Install (one time only)

- **Python 3.12 or 3.13:** https://www.python.org/downloads/ (during setup, tick **"Add python.exe to PATH"**)
- **Git:** https://git-scm.com/download/win

## 2. Get the project

Open **PowerShell** and run:

```powershell
cd $HOME\Desktop
```
```powershell
git clone https://github.com/zainmalik688/reviewguard.git
```
```powershell
cd reviewguard
```

(No Git? On the GitHub page click **Code → Download ZIP**, unzip it, and open PowerShell in that folder.)

## 3. Install the packages

```powershell
python -m pip install -r requirements.txt
```

## 4. Prepare the data and train the model (about 2 minutes)

```powershell
python prepare_data.py
```
```powershell
python train_baseline.py
```

The first command downloads both datasets by itself (needs internet, about 17 MB).

## 5. Start the website

```powershell
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

- Click an example (**Fake example**, **Genuine example** or **Unclear example**), then **Check review**.
- Or paste any product review and click **Check review**.
- To stop the website, press **Ctrl + C** in PowerShell.

## 6. Run the tests (optional, for the teacher)

```powershell
python -m pytest
```

All 20 tests should pass.

## If something goes wrong

| Problem | Fix |
|---|---|
| `python` is not recognised | Reinstall Python and tick **"Add python.exe to PATH"**, then open a new PowerShell |
| "An Application Control policy has blocked this file" | Install **Docker Desktop** (https://www.docker.com/products/docker-desktop/), start it, then run the command below inside the project folder and open http://127.0.0.1:5000 |
| `No module named ...` | Run step 3 again |
| "No model found" error | Run step 4 again |

Docker command (only if Windows blocks Python packages; it does steps 3–5 for you):

```powershell
docker run --rm -p 127.0.0.1:5000:5000 -v "${PWD}:/w" -w /w python:3.13-slim sh -c "pip install -q -r requirements.txt && python prepare_data.py && python train_baseline.py && flask --app app run --host 0.0.0.0"
```

## What to show the teacher

1. The website: the **Fake example** gives "Likely fake" with the suspicious words highlighted; the **Genuine example** gives "Likely genuine".
2. `README.md`: full project description, results and diagrams.
3. `PROGRESS_REPORT.md`: steps done, results, difficulties and what is left.
