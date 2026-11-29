# Standalone simulator extraction

Source: `asaelbarilan/drones_architecture_comparison_paper`, local `uav_arch_lab` snapshot, 2026-11-29. The exact source hashes and file allowlist are in `extraction.json`. This is an extracted simulator package, not a copy of the architecture paper, its experiments or model weights.

Preserved: 36 named capability scenarios, their builders/configurations, camera projection, RGB/depth rasterizer, geometry, typed observations and original first-order velocity dynamics. Namespace changed from `uavlab` to `uavsim`. A minimal environment registry replaces the full architecture/model plugin registry. Source code in the original repository remains in place for backward compatibility; the independent simulator now develops here.

New: a shared-world swarm environment, per-agent observations and delayed messages, coalition rescue tasks, agent failures, swept inter-drone collisions, experiments and a replay renderer. The original single-UAV tasks remain single-UAV tasks; the new SAR scenarios define their own collective scoring. Existing paper benchmark outcomes are not reinterpreted as swarm results.

The upstream package declared MIT in its pyproject but had no LICENSE file in the extracted checkout. This extraction does not invent a copyright notice or change licensing terms. The owner selected the public repository `asaelbarilan/robo_simulations` for this extracted environment. No additional license grant is asserted here.

Development/smoke seeds use 1060-1064. The original paper's held-out seeds 1-40 are not used for new tuning or demos. New swarm experiments use explicitly labeled development seeds >=1000 and are not external validation.
