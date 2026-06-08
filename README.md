# Target Finder

A 3D target locator that pins down a hidden target's position using only coarse
distance feedback — the kind you get from a "seeker" or locator that reports how
close you are without telling you *where*.

You stand at a position, record the feedback level, and the tool narrows down where
the target can be. Repeat from a few spots and the estimate converges.

![Demo: candidate cloud converging on a target](docs/demo.png)

> *The candidate cloud (colored points) after a few readings. Green triangles are the
> positions you took readings from; the cyan star is the current best estimate.*

## Background

This was built for a **Made in Abyss**–themed Minecraft server, where valuable relics
could only be found by ear: a relic locator played different sounds depending on how
close you were, slowly changing as you moved — but never telling you the direction.
Pinpointing a relic by sound alone is tedious, so this tool turns those coarse
"warmer / colder" audio cues into actual coordinates. Take a few readings from
different spots, feed in the distance band each one implies, and the tool triangulates
where the relic must be.

The approach is generic, though — anything that gives you distance-only feedback from
known positions can be located this way.

## How it works

It's a [particle filter](https://en.wikipedia.org/wiki/Particle_filter). The space
is seeded with 50,000 candidate points ("particles"). Each reading you add carves
away every particle whose distance from your position is inconsistent with the
feedback level. The surviving cloud is where the target must be; its centroid is the
estimate. When the cloud gets sparse, particles are resampled around the survivors to
keep resolution high.

### Feedback levels

Each level maps to a distance band from your position:

| Feedback | Distance to target |
|----------|--------------------|
| `near`   | 0–25 blocks        |
| `close`  | 25–50 blocks       |
| `medium` | 50–100 blocks      |
| `far`    | 100–150 blocks     |
| `none`   | more than 150 blocks |

## Setup

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
python target_finder.py
```

A matplotlib window opens with a live 3D view.

## Usage

1. Enter your current **X / Y / Z** coordinates.
2. Pick the **feedback** level the seeker reports.
3. Click **Add Reading**. The candidate cloud filters down and the cyan star marks
   the current best estimate.
4. Move to a new position and repeat. Three or four readings from spread-out spots
   usually localize the target tightly.

- **Remove** deletes a reading by its number (the readings are listed in the info
  panel) and rebuilds the estimate from the rest.
- **Reset** clears everything and starts over.

Readings are saved to `readings.json` automatically and reloaded on the next launch,
so you can close the window and pick up where you left off. This file is per-user
runtime state and is git-ignored.

## License

[MIT](LICENSE) — free to reuse, modify, and redistribute, with attribution.
