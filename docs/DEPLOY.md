# Deploying BlunderRadar

Two pieces can be hosted for free: the **dashboard** (Streamlit Community Cloud) and the
**scoring API** (Render, Docker). Neither needs Kafka; the live-feed tab simply shows "No
live data yet" on a hosted copy.

Status: the dashboard entrypoint and the API were smoke-tested in a clean environment with
only the files in `requirements.txt` installed. They have **not** been deployed to Streamlit
Cloud or Render from the build environment, so expect to adjust a setting or two.

## 1. Push the project to GitHub
```bash
cd BlunderRadar
git remote add origin https://github.com/<your-username>/blunderradar.git
git branch -M main
git push -u origin main
```
The repository includes the trained model (`models/`, about 6 MB) and sample data. The large
training data (`data/processed/`) is git-ignored on purpose.

## 2. Dashboard on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** -> choose your repository, branch `main`.
3. **Main file path:** `streamlit_app.py`
4. **Advanced settings:** Python version **3.11**.
5. Deploy. The first build takes a few minutes. You get a public URL like
   `https://<name>.streamlit.app`.

`requirements.txt` lists the runtime dependencies and `packages.txt` installs `libgomp1`
(needed by LightGBM). If the app reports an import error, the build log names the missing
package.

## 3. API on Render
1. Go to https://render.com, **New** -> **Blueprint**, and select the repository (it reads
   `render.yaml`).
2. Deploy. The Docker image installs the package, copies the model and starts
   `blunder-radar serve api` on the `$PORT` Render provides.
3. Open `https://<service>.onrender.com/docs` for the interactive API page and
   `/health` for a status check.

Free instances sleep after a period of inactivity, so the first request after a pause can
take around a minute. The API has no authentication; that is fine for a demo but add an API
key or rate limit before exposing it more widely.

## 4. After deploying
- Put both URLs at the top of the README and on your resume and LinkedIn.
- Try the checklist: dashboard -> *Game review* -> *Analyze game*; then
  `curl https://<service>.onrender.com/health`.
- To update the live app, push to `main`; both hosts redeploy automatically.

## Retraining before a redeploy
```bash
pip install -e ".[all]"
blunder-radar model train
git add models docs && git commit -m "retrained model" && git push
```
Use the same scikit-learn and LightGBM versions as in `requirements.txt`, otherwise the
saved model prints a version warning when it is loaded.
