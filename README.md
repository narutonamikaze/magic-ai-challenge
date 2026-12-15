# Vera Context Studio

This repository contains the challenge bot, its synthetic seed data, the dataset expansion script, canonical submission output, and Render deployment configuration.

## Run locally

```powershell
python -m pip install -r requirements.txt
python dataset\generate_dataset.py --seed-dir dataset --out dataset\expanded
python generate_submission.py
python -m uvicorn bot:app --host 0.0.0.0 --port 8080
```

API health check: `http://localhost:8080/v1/healthz`

Run focused tests with:

```powershell
python -m unittest test_bot.py -v
```

## Deploy to Render

The repository includes `render.yaml` and a Dockerfile. Push the repository to GitHub, then in Render choose **New → Blueprint**, connect the repository, and apply the `vera-context-studio` service. Render will build the image and use `/v1/healthz` for health checks. The public service URL is the submission base URL; the judge calls the `/v1/*` endpoints.

## Design notes

`bot.py` implements a deterministic composer over category, merchant, trigger, and optional customer contexts. It stores versioned contexts, skips expired or duplicate triggers, and tracks opt-outs, auto-replies, deferrals, and explicit intent. Customer outreach is checked against the customer's merchant and recorded consent scope. Messages use pushed data only; the bot does not claim to publish, book, or dispatch without an execution tool.

Rules make outputs fast, auditable, and repeatable, but less flexible than an LLM. Incomplete alerts may be withheld or escalated to the merchant instead of guessed.
```
