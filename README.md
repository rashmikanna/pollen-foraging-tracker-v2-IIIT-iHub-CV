# Pollen Foraging Tracker v2 🐝

Detecting bees that return to the hive carrying pollen, then tracking and counting them from video.

**Status:** in progress.

This is a personal continuation of my [internship prototype](https://github.com/rashmikanna/IIIT-iHub-CV-Internship), which detected bees only.

## The Question

Can a model spot pollen-carrying bees at a hive it has never seen before?

## Plan

1. Explore the dataset and its labels
2. Split by hive, so test hives are never seen in training
3. Train a YOLO detector
4. Compare results on seen and unseen hives
5. Track bees and count the ones carrying pollen

## Data

Sledevic, T. and Vdoviak, G. (2025). Bee, pollen, drone and wasp detection dataset at the hive entrance. Zenodo. [10.5281/zenodo.14929559](https://doi.org/10.5281/zenodo.14929559). Licensed under CC BY 4.0. The images are not copied into this repository.
