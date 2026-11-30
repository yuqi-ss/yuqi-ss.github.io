# GoalWAM — RL Design

Maintained design note for GoalWAM online RL. The current revision covers the
RoboTwin Flow-DPPO run, its sampler and Critic, validation, and comparison with
the earlier GoalWAM PPO and the two reference implementations.

Target public site: **https://yuqi-ss.github.io/**

## Maintain the content

- Edit [`content/design.md`](content/design.md), the canonical Chinese design note.
- Edit diagrams and the page shell in `_includes/`; styling and interactions live in `assets/`.
- Update the reviewed date and document revision in `scripts/build.py` when reviewing a new design revision.
- Keep method evidence, implementation choices, deployment status and experimental claims distinct.
- Do not copy private configs, absolute cluster paths, credentials, data or checkpoints into this repository.

## Build and validate

```bash
python -m pip install -r requirements.txt
python scripts/build.py
python scripts/check.py
node scripts/check-interactions.js
python -m http.server 8000 --directory _site
```

Open http://localhost:8000 for local preview. The deployed site is fully static;
it has no runtime dependencies, external script CDNs, analytics or credential requirements.
The architecture filter, sampler explorer and KL mask calculator run locally in the browser.
The full note remains readable without JavaScript.

## Publish with GitHub Pages

In this repository's **Settings → Pages → Build and deployment**, select
**GitHub Actions** as the source. The checked-in workflow builds and checks pull
requests, and deploys successful main-branch builds to Pages. It uses the
repository-provided `GITHUB_TOKEN`; no secret needs to be added to the website.

Every change to `main` rebuilds the site. Document source is downloadable as
`design.md`, and the page footer includes its content hash and a link to commit history.
Publication is complete only after the Pages workflow succeeds and the public
URL returns the new document.
