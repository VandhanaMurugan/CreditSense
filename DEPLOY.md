# Deploying the CreditSense demo (one link)

`Dockerfile.demo` builds one container that serves the UI and the scoring API from the same address.
The model is the frozen **v2.0.0** bundle. Nothing is retrained when you deploy.

| What | Where |
|---|---|
| UI | `https://<your-app>/` |
| API documentation | `https://<your-app>/docs` |
| Health check | `https://<your-app>/health` → `{"status":"ok","model_version":"2.0.0"}` |

## Option A: Render (free, all in the browser, recommended)

1. Merge this branch into the branch you will deploy (or deploy the branch itself).
2. Go to <https://render.com> and sign in with GitHub.
3. Click **New +** → **Web Service** → choose the repository **VandhanaMurugan/CreditSense**.
4. Fill in:
   - **Branch:** the branch with `Dockerfile.demo` (e.g. `final-submission`)
   - **Language / Runtime:** Docker
   - **Dockerfile Path:** `./Dockerfile.demo`
   - **Instance type:** Free
5. Click **Create Web Service**. The first build takes about 10 minutes.
6. When the log says `Application startup complete`, open the address Render shows (it ends in `.onrender.com`).
7. Check `/health` first, then the UI.

Free instances sleep after 15 minutes without visits. The first visit after that takes about a minute.
**Open the link 2 minutes before the review starts.**

## Option B: Hugging Face Spaces (free)

1. Go to <https://huggingface.co/new-space>.
2. Name it `creditsense`, choose **Docker** → **Blank**, hardware **CPU basic (free)**, and click **Create Space**.
3. In the Space, open **Files** → **Add file** → **Upload files**, and drag in from the repository:
   `creditsense/`, `models/`, `data/GiveMeSomeCredit_dataset.csv`, `data/demo/`, `ui/` (without `node_modules`),
   `phase2/outputs/`, `results/`, `requirements.txt`.
4. Upload `Dockerfile.demo` as well, then rename it to `Dockerfile` (Spaces only reads that name).
5. Edit the Space's `README.md` and make sure its top block contains `sdk: docker` and `app_port: 7860`.
6. Wait for the status to turn **Running**, then open the Space.

## Option C: on your own laptop (backup for the review)

Run these lines one at a time in PowerShell from `D:\Projects\CreditSense-ui`:

```
.venv\Scripts\python -m pip install -r requirements.txt
cd ui
npm install
$env:VITE_API_BASE_URL=""
npm run build
cd ..
$env:CREDITSENSE_UI_DIR="$PWD\ui\dist"
.venv\Scripts\python -m uvicorn creditsense.api:app --port 7860
```

Then open <http://localhost:7860>. Keep the window open during the demo.

## What was checked

- `make test`: 51 tests pass, including the same-origin UI mount (`tests/test_ui_mount.py`).
- UI: 19 component tests pass and the production build type-checks.
- The built UI was served by the API on one port, and all seven screens were opened and checked against the API
  (policy simulator, main policy: cost 257.2 per 1,000, 9.8% of defaulters auto-approved).
- **Not checked:** the image build itself. It needs Docker Hub, which the build environment could not reach.
  The first Render or Hugging Face build is therefore the first real image build. If it fails, the log line names the step.
