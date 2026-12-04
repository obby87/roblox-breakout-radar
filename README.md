# Roblox Breakout Radar

A forecaster that ranks undervisited Roblox games by their chance of passing 100,000 visits within 30 days. It first estimates the kind of week from platform-wide drift over all games in the snapshot (nothing / quiet / normal / viral), then scores each eligible game (under 25,000 visits) with a gradient-boosted tree model on 18 features — growth slopes over nonzero days, a spike-robust recent level, favorites share, session length, and their interactions — and returns the top-k by predicted breakout probability, with k set by the estimated week kind (0 / 2 / 5 / 10).

[Competition](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/obby87/roblox-breakout-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/obby87/roblox-breakout-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## Usage

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py <id>       # reads /input/<id>.in
python3 main.py in.json out.json   # explicit paths (local testing)
```

Python 3.13, standard library only. Deterministic, no network, runs in ~0.1 s per snapshot. The fitted model weights live in `model.json` (a text data file of fitted weights, as the rules allow).
