# Pollen Foraging Tracker v2

This project uses computer vision to identify honey bees carrying pollen at the hive entrance. It is a continuation of my [internship prototype](https://github.com/rashmikanna/IIIT-iHub-CV-Internship) at iHub-Data, IIIT Hyderabad, which detected bees only.

![Detections on a hive the model never saw in training](results/examples/unseen_hive_20230711b.jpg)
*Detections on a hive the model never saw during training. Dark blue: bee. Light blue: pollen bee.*

## Why Pollen?

Pollen is a colony's main source of protein. Bees carry it home in visible loads on their hind legs. How many bees are susscessful in foraging depends on what is flowering nearby, the weather and the colony's requirements.

## How It Can Help the Environment

Bees forage over a 3-7 km radius around the hive, so the amount of pollen they bring back can indicate the health of the environment. Counting pollen-carrying bees over time could help show when flowers are scarce or a colony is struggling, using only a camera and without opening the hive. It can also help study pollinator activity as they are the world's most important pollinators




The dataset's standard train and validation sets contain frames from the same recording sessions, so a normal validation score mostly measures familiar hives. To test new hives, I grouped the frames by recording session, matched sessions filmed at the same ramp by looking at them, and held out three hives completely.

## Method

| Step | Details |
|---|---|
| Data | 11,617 frames from 15 hives, with bee, pollen-bee, drone and wasp labels |
| Held-out hives | One hive filmed in 2018, plus one ramp filmed in both June and July 2023 |
| Models | Two YOLO26s models, trained for 30 epochs at 1024 px on two Kaggle T4 GPUs |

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

- Bees are detected very accurately in both models compared to pollen bees.
- The model mostly misses pollen bees rather than inventing them. On unseen hives it finds about 55% of pollen bees, against about 70% for the seen model, while about 91% of its pollen-bee detections are correct.
- The more different the hive, the bigger the drop. The 2018 hive, recorded five years earlier with a different ramp, shows the largest gap.

## Next Steps

- Test on footage from another country, such as the VnPollenBee dataset
- Try ways to close the gap, such as stronger colour and lighting augmentation

## Data

Sledevic, T. and Vdoviak, G. (2025). Labeled dataset for bee, pollen, drone and wasp detection at the hive entrance. Zenodo. [10.5281/zenodo.14929560](https://doi.org/10.5281/zenodo.14929560). Licensed under CC BY 4.0. The images are not copied into this repository, apart from the two example detections in `results/examples`.
