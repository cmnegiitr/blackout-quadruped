# Blackout: can a robot walk with its senses cut?






**[Try the live demo](https://cmnegiitr.github.io/blackout-quadruped/)** (runs in your browser, nothing to install)

Two simulated Unitree Go1 robots with the same body, sensors and training setup. The *reflex* robot reacts to what it
senses now plus its own last command. The *memory* robot also has a recurrent layer (GRU). Cut every sensor, shove them, and watch
the live dashboard: speed, body tilt, foot contacts and shoves survived.

## Result
Share still standing after a 1.6 m/s sideways shove, 200 simulated trials per training run:

| | Reflex, run 1 | Reflex, run 2 | Memory, run 1 | Memory, run 2 |
|---|---|---|---|---|
| Senses on | 100% | 42% | 71% | 61% |
| Senses cut | 1% | 0% | 100% | 100% |

In the dark, memory wins in both runs. With senses on there is no clear winner.

**Limits:** simulation only, flat ground, two training runs per robot. At 2.0 m/s in the dark the memory robot stays up in
only 37% of trials. Why it survives 1.6 m/s more often in the dark than with its senses on is not explained yet.

## What is in here
| File | What it does |
|---|---|
| `env.py` | The robots, rewards, shoves and sensor failures |
| `train.py` | Reinforcement learning (PPO), written out in full in PyTorch |
| `evaluate.py` | The shove test |
| `export_web.py`, `make_model.py` | Pack the robot and its brains for the web page |
| `docs/` | The live demo: MuJoCo in WebAssembly, three.js |
| `runs/` | The trained robots |

## Run it on your computer (needs only Python 3; no packages)
    python serve.py                       # opens http://localhost:8000

## Repeat the shove test (Python 3.10 or newer)
    pip install -r requirements.txt
    python evaluate.py --n 50             # the trained robots are in runs/

## Train your own
    python train.py reflex --seed 2
    python train.py memory --seed 2       # roughly 15 minutes each
    python evaluate.py --seeds 2
    python export_web.py brains 2         # puts your robots into the web page (replaces docs/brains.json)

`make_model.py` and `python export_web.py` without `brains` rebuild the robot itself; they need
`git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie men` first.

The published numbers average two training runs per robot (4,096,000 steps each), 200 trials per run and bar.
Both runs are in `runs/`; the web page shows the first (seed 0). To test both: `python evaluate.py --seeds 0 1`.
In `results.json` from
evaluate.py, "lit" is senses on and "dark" is senses cut. A new training run will give somewhat different numbers.

## Credits
- Robot model: Unitree Go1 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), BSD-3-Clause, (c) Unitree Robotics (`LICENSE-go1`)
- Physics: [MuJoCo](https://github.com/google-deepmind/mujoco), Apache 2.0 (`LICENSE-mujoco`)
- Rendering: [three.js](https://threejs.org), MIT
- Built with Claude. Not affiliated with Unitree or Google DeepMind.
