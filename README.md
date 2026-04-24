# Microbloom: Microbial Ecological Stability & Simulation Engine

**Framework:** Unified Process Metaphysics (UPM) | **Module:** Ecological Systems Simulation

## Overview
`microbloom` is a lattice-based spatial simulation engine designed to model the stability dynamics of complex microbial ecosystems. The core implementation, `microbial_bloom_sim_middleway_tuned.py`, utilizes cellular automata-like spatial propagation to study the emergence of stability and "blooms" within a multi-species biofilm.

This simulation focuses on the **"Middle Way"**—a specific tuning of nutrient cycling and species interaction that prevents ecological collapse and maintains a self-sustaining homeostatic state.

## Scientific Context
The model tracks the interaction between 13 distinct biological agents (including Cyanobacteria, Heterotrophs, and Nitrogen-fixing agents) and 8 nutrient fields (co2, oxygen, ammonia, etc.). It is designed to test how localized nutrient fluctuations trigger state changes between "active" and "dormant" life phases.



## Technical Capabilities
- **Multi-Species Dynamics:** Real-time tracking of 13 species, including specific reactivation logic for dormant agents.
- **Resource Cycling:** Integrated nutrient field modeling (N, P, O2, C) that acts as the primary constraint on biological growth.
- **Spatial Snapshotting:** Automated generation of high-resolution spatial heatmaps, allowing for the observation of biofilm maturation and nutrient depletion zones.

## The "Middle Way" Tuning
The logic within `microbial_bloom_sim_middleway_tuned.py` identifies the critical parameter set where biological proliferation balances against resource exhaustion. This is a foundational experiment in predicting "Bloom" events before they occur in real-world closed-system vivariums and aquariums.

## Intellectual Property & Citation
This simulation engine, including the specific reactivation logic and the "Middle Way" tuning parameters, is the intellectual property of **Dustin Bryan McClain (© 2026)**.

### How to Cite
If utilizing this simulation code for ecological research, systems biology modeling, or derivative vivarium design, you are required to provide proper attribution:

> McClain, D. B. (2026). *Microbloom: An Ecological Stability & Simulation Engine for Multi-Species Microbial Ecosystems.* https://github.com/Vursapama/microbloom

### License
This project is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC 4.0)** license.
