# Blackout: can a robot walk with its senses cut?

[![Live demo](https://img.shields.io/badge/demo-live_in_browser-00836f)](https://cmnegiitr.github.io/blackout-quadruped/)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)
![MuJoCo 4.2.0](https://img.shields.io/badge/MuJoCo-4.2.0-e23a22)
![PyTorch PPO](https://img.shields.io/badge/PyTorch-PPO-ee4c2c)

Two simulated quadrupeds walk side by side with the same body, sensors and training setup. Only one has a learned memory.
Cut every sensor, shove them both, and see which one stays on its feet.

<p align="center">
  <a href="media/blackout-demo.mp4"><img src="media/blackout-demo.gif" width="480" alt="Two robots walk side by side. The scene goes dark as their sensors are cut, both are shoved, the reflex robot falls and the memory robot keeps walking, while a dashboard plots speed, tilt and foot contacts."></a>
</p>
<p align="center">
  <a href="media/blackout-demo.mp4">Full-quality video</a> · <a href="https://cmnegiitr.github.io/blackout-quadruped/">Try it live in your browser</a>
</p>

## Key result

Share of robots still standing after a 1.6 m/s sideways shove, in 200 simulated trials per training run:

| Condition | Reflex, run 1 | Reflex, run 2 | Memory, run 1 | Memory, run 2 |
|---|---:|---:|---:|---:|
| All sensors cut | 1% | 0% | **100%** | **100%** |
| Sensors working | 100% | 42% | 71% | 61% |

With the sensors cut, the memory robot wins in both training runs. With the sensors working, there is no clear winner.

## The two robots

| | Reflex robot | Memory robot |
|---|---|---|
| Body | Unitree Go1, 12 motors | Same |
| Inputs | Tilt, turn rate, joint angles and speeds, walking command, sensor status, its own last command | Same |
| Network | Feed-forward | Same inputs through a GRU with 128 units |
| What it carries forward | Its last command, from 20 ms ago | Its last command and a learned hidden state |

Neither robot has a camera or can feel its feet touch the ground. When a sensor is cut, its readings become zero and the robot is told that the sensor is dead.

```mermaid
flowchart LR
  S[Tilt, turn rate and joint sensors] --> X{Blackout switch}
  C[Walking command and last action] --> P
  X --> P[Policy network, 50 Hz]
  P --> M[12 joint targets]
  M --> B[MuJoCo physics]
  B --> S
  P <-. memory robot only .-> H[(GRU hidden state)]
```

## Live dashboard

The demo runs MuJoCo and both neural networks in the browser through WebAssembly, with no server. The dashboard shows forward speed,
body tilt, foot contacts and shoves survived. **Run 10 shoves in the dark** repeats the experiment automatically.

<p align="center"><img src="media/dashboard.png" width="720" alt="The demo page in blackout mode: both robots above a dashboard with speed, tilt and foot-contact charts and a score of 0 out of 10 for the reflex robot and 10 out of 10 for the memory robot"></p>

## Quick start

**Run the demo.** This needs Python 3 and an internet connection, with no packages to install:

```bash
git clone https://github.com/cmnegiitr/blackout-quadruped.git
cd blackout-quadruped
python serve.py                         # opens http://localhost:8000
```

**Repeat the shove test** with the trained robots (Python 3.10 or newer):

```bash
pip install -r requirements.txt
python evaluate.py --seeds 0 1          # add --n 50 for a faster, rougher test
```

**Train your own robots.** No GPU needed; roughly 15 minutes each:

```bash
python train.py reflex --seed 2
python train.py memory --seed 2
python evaluate.py --seeds 2
python export_web.py brains 2           # puts your robots into the web demo
```

<details>
<summary>Rebuild the robot model</summary>

`make_model.py` and `python export_web.py` (without `brains`) rebuild the robot from its source files, which you need to fetch first:

```bash
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie men
```

</details>

## Method

- **Training:** PPO with 128 parallel robots and 4,096,000 control steps per run. During training only, the critic sees the true state for both robots.
- **Sensor failures:** at random times, tilt sensing, joint sensing or both go dead for 0.1 to 4 seconds.
- **Shoves in training:** random directions, up to 1.0 m/s. The 1.6 m/s test is harder than anything seen in training.
- **Variation:** floor friction, body mass and sensor noise are randomised.
- **Test:** walk at 0.6 m/s, cut all sensors for 4 seconds, and shove sideways 0.3 seconds in. A robot survives if it never falls. The "sensors working" trials repeat the same shoves with nothing cut.

## Limitations

- Simulation only, on flat ground. Nothing here has been tested on a real robot.
- Two training runs per robot is a small sample.
- Memory has limits: at 2.0 m/s in the dark, the memory robot stays up in only 37% of trials.
- In both runs, the memory robot survives 1.6 m/s more often in the dark than with its sensors working. This is not explained yet.

## Repository layout

| Path | Contents |
|---|---|
| `env.py` | Simulation, rewards, shoves and sensor failures |
| `train.py` | PPO and both networks, in plain PyTorch |
| `evaluate.py` | The shove test |
| `make_model.py`, `export_web.py` | Build the robot and pack it for the web |
| `serve.py` | Runs the demo on your computer |
| `docs/` | The web demo, hosted with GitHub Pages |
| `runs/` | Trained robots: seeds 0 and 1 |
| `media/` | Video and images |

## Related work

[Reinforcement Learning on Cost-Constrained Quadrupedal Hardware](https://arxiv.org/pdf/2607.26434) compares recurrent and
feed-forward walking policies under sensor noise on a low-cost quadruped.

## Credits

- **Robot model:** Unitree Go1 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), BSD-3-Clause, © Unitree Robotics ([licence](LICENSE-go1))
- **Physics:** [MuJoCo](https://github.com/google-deepmind/mujoco), Apache 2.0 ([licence](LICENSE-mujoco))
- **Rendering:** [three.js](https://threejs.org), MIT
- **Development:** built with Claude

This project is not affiliated with Unitree or Google DeepMind.
