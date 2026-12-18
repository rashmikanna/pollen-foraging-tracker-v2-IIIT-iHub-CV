# Pollen Foraging Tracker v2

This project uses computer vision to find honey bees carrying pollen at the hive entrance. It is a continuation of my [internship prototype](https://github.com/rashmikanna/IIIT-iHub-CV-Internship) at iHub-Data, IIIT Hyderabad, which detected bees only.

![Detections on a hive the model never saw in training](results/examples/unseen_hive_20230711b.jpg)
*Detections on a hive the model never saw during training. Dark blue: bee. Light blue: pollen bee.*

## Why Pollen?

Pollen is a colony's main source of protein, and foragers carry it home in visible loads on their hind legs. How much comes in depends on what is flowering nearby, the weather and what the colony needs.

## How It Can Help the Environment

Bees forage over a wide area around the hive, so the pollen they bring back says something about the land around them. Counting pollen-carrying bees over time could help show when flowers are scarce or a colony is struggling, using only a camera and without opening the hive.

## The Question

A detector is only useful to a beekeeper if it works on their hive, not just the hives it was trained on. So the question here is:

**How well does a pollen-bee detector work on hives it has never seen?**

The dataset's standard train and validation sets contain frames from the same recording sessions, so a normal validation score mostly measures familiar hives. To test new hives, I grouped the frames by recording session, matched sessions filmed at the same ramp by looking at them, and held out three hives completely.

## Method

| Step | Details |
|---|---|
| Data | 11,617 frames from 15 hives, with bee, pollen-bee, drone and wasp labels |
| Held-out hives | One hive filmed in 2018, plus one ramp filmed in both June and July 2023 |
| Models | Two YOLO26s models, trained for 30 epochs at 1024 px on two Kaggle T4 GPUs |
| Unseen model | Trained only on the other hives |
| Seen model | Same number of frames and pollen bees, sampled from all hives |
| Test set | 568 frames from the held-out hives, the same for both models |
| Repeats | Two training runs with different random seeds |

The seen model never trains on the test frames themselves. It only sees other frames of the same hives, which is what a random split does.

## Results

Pollen-bee AP50 (1.0 is perfect), on the same 568 test frames:

| Run | Seen hives | Unseen hives | Gap |
|---|---|---|---|
| Run 1 | 0.899 | 0.779 | 0.12 |
| Run 2 (matched pollen counts, new seed) | 0.890 | 0.762 | 0.13 |

All classes, run 2:

| Class | Seen hives | Unseen hives | Gap |
|---|---|---|---|
| Bee | 0.972 | 0.926 | 0.05 |
| Pollen bee | 0.890 | 0.762 | 0.13 |
| Drone | 0.956 | 0.686 | 0.27 |

Pollen bees by held-out hive, run 2:

| Hive | Seen | Unseen |
|---|---|---|
| 2018 hive | 0.845 | 0.657 |
| June 2023 ramp | 0.835 | 0.783 |
| July 2023 ramp | 0.928 | 0.877 |

Full results are in [`results/`](results).

## What I Found

- **Bees carry over to new hives, pollen bees less so.** The drop for pollen bees is more than twice the drop for bees, and the same happened in both runs.
- **The model mostly misses pollen bees rather than inventing them.** On unseen hives it finds about 55% of pollen bees, against about 70% for the seen model, while about 91% of its pollen-bee detections are correct.
- **The more different the hive, the bigger the drop.** The 2018 hive, recorded five years earlier with a different ramp, shows the largest gap.
- **A normal validation score hides this.** On new frames from its own training hives, the unseen model scores 0.925 for pollen bees, about the same as the seen model.
- **Drones show the largest gap,** though the test set has few of them. Wasps are too rare in the test set to measure.

## Limitations

- Three held-out hives from one apiary, so these numbers may not hold for other places, cameras or seasons.
- Two training runs. The seed changed the unseen score by about 0.02, which is small next to the gap.
- Hive identity was worked out from file names and pictures of each ramp, not from the dataset's documentation.
- Frames from one session are often similar to each other, which makes the seen scores optimistic.

## Repository

| Folder | Contents |
|---|---|
| `notebooks/` | Dataset exploration |
| `code/` | Data preparation and training code, run as Kaggle notebooks |
| `results/` | Result tables and example detections |

## Next Steps

- Track individual bees across video frames and count those arriving with pollen
- Test on footage from another country, such as the VnPollenBee dataset
- Try ways to close the gap, such as stronger colour and lighting augmentation

## Data

Sledevic, T. and Vdoviak, G. (2025). Labeled dataset for bee, pollen, drone and wasp detection at the hive entrance. Zenodo. [10.5281/zenodo.14929560](https://doi.org/10.5281/zenodo.14929560). Licensed under CC BY 4.0. The images are not copied into this repository, apart from the two example detections in `results/examples`.
