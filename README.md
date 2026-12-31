# yuqi-ss.github.io

Public site: **https://yuqi-ss.github.io/**

The root page is empty. Each task is a suffix page:

- GoalWAM-RL: https://yuqi-ss.github.io/goalwam-rl/
- RoboRM original success/failure match: https://yuqi-ss.github.io/roborm-match/
- RoboRM pilot perturbation compare: https://yuqi-ss.github.io/roborm_pilot/

## GoalWAM-RL

Maintained design note for GoalWAM online RL. It documents the 36k multi-task
RoboTwin PPO run with one sampled SDE step per chunk, action-level clipping,
an online Critic, and earlier Hanging Mug GRPO and PPO results.

- Edit [`content/design.md`](content/design.md), the canonical Chinese design note.
- Edit diagrams and the page shell in `_includes/`; styling and interactions live in `assets/`.
- Update the reviewed date and document revision in `scripts/build.py` when reviewing a new design revision.
- Keep method evidence, implementation choices, deployment status and experimental claims distinct.
- Do not copy private configs, absolute cluster paths, credentials, data or checkpoints into this repository.

## RoboRM pages

Static copies live in `static/roborm-match/` and `static/roborm_pilot/`. The pilot
page shows initial state, original success, generated success and perturbation.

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
The architecture filter, sampler explorer and PPO clipping example run locally in the browser.
The full note remains readable without JavaScript.

## Publish with GitHub Pages

In this repository's **Settings → Pages → Build and deployment**, select
**GitHub Actions** as the source. The checked-in workflow builds and checks pull
requests, and deploys successful main-branch builds to Pages. It uses the
repository-provided `GITHUB_TOKEN`; no secret needs to be added to the website.

Every change to `main` rebuilds the site. GoalWAM-RL source is downloadable as
`goalwam-rl/design.md`, and the page footer includes its content hash and a link to commit history.
Publication is complete only after the Pages workflow succeeds and the public
URL returns the new document.
