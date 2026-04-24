from __future__ import annotations



from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import convolve2d


class Cell(IntEnum):
    EMPTY = 0
    CYANO = 1
    HET = 2
    NITROSO = 3
    DENO = 4
    DORMANT_CYANO = 5
    NITOX = 6
    DORMANT_DENO = 7
    ALGAE = 8
    DORMANT_ALGAE = 9
    ACTINO = 10
    ALPHA = 11
    CILIAD = 12


ACTIVE_CELLS = {
    Cell.CYANO,
    Cell.HET,
    Cell.NITROSO,
    Cell.DENO,
    Cell.NITOX,
    Cell.ALGAE,
    Cell.ACTINO,
    Cell.ALPHA,
    Cell.CILIAD,
}

DORMANT_MAP = {
    Cell.CYANO: Cell.DORMANT_CYANO,
    Cell.ALGAE: Cell.DORMANT_ALGAE,
    Cell.DENO: Cell.DORMANT_DENO,
}

REACTIVATION_MAP = {v: k for k, v in DORMANT_MAP.items()}
FIELD_NAMES = ("co2", "organic", "oxygen", "ammonia", "nitrite", "nitrate", "ph")


@dataclass
class SimConfig:
    N: int = 125
    timesteps: int = 4000
    dt: float = 0.01
    rng_seed: int = 42
    graph_steps: Tuple[int, ...] = (0, 1000, 2000, 3000, 3999)

    D_co2: float = 0.05
    D_organic: float = 0.02
    D_ammonia: float = 0.008
    D_oxygen: float = 0.02
    D_nitrite: float = 0.01
    D_nitrate: float = 0.001
    D_ph: float = 0.0005
    D_micronutrient: float = 0.01

    decay_organic: float = 0.0015
    decay_ammonia: float = 0.000005
    decay_oxygen: float = 0.00001
    decay_nitrite: float = 0.000005
    decay_nitrate: float = 0.000001
    nutrient_sink: float = 0.000005
    oxygen_trickle: float = 0.00002
    co2_replenish: float = 0.003

    photo_rate: float = 0.003
    respiration_rate: float = 0.005
    oxidation_rate: float = 0.001
    ammonia_release: float = 0.02
    sugar_yield_cyano: float = 0.3
    sugar_yield_algae: float = 0.4

    organic_carrying_capacity: float = 0.001
    ammonia_carrying_capacity: float = 0.0005
    nitrite_carrying_capacity: float = 0.0005
    nitrate_carrying_capacity: float = 0.002
    dormant_oxygen_trigger: float = 0.0005
    reactivation_oxygen_threshold: float = 0.001
    max_dormant_steps: int = 50

    neutral_ph: float = 7.0
    detection_floor: float = 1e-6
    memory_gain: float = 0.05
    hardening_gain: float = 0.1
    collapse_gain: float = 2.0
    equilibrium_epsilon: float = 1e-12


@dataclass
class AgentTraits:
    spread_cap: int
    spread_chance: float
    growth_threshold: float
    survival_threshold: float
    ph_min: float
    ph_max: float


@dataclass
class Fields:
    light: np.ndarray
    co2: np.ndarray
    organic: np.ndarray
    dom_refractory: np.ndarray
    oxygen: np.ndarray
    ammonia: np.ndarray
    nitrite: np.ndarray
    nitrate: np.ndarray
    ph: np.ndarray
    biofilm: np.ndarray
    memory: np.ndarray
    micronutrient: np.ndarray
    siderophore: np.ndarray
    metal_memory: np.ndarray
    dormant_steps: np.ndarray
    low_oxygen_steps: np.ndarray
    te_resolved: np.ndarray
    hz_local: np.ndarray
    detection_threshold: np.ndarray
    collapse_mask: np.ndarray


@dataclass
class Metrics:
    graph_data: Dict[str, List[float]] = field(default_factory=lambda: {
        'CYANO': [], 'ALGAE': [], 'HET': [], 'NITROSO': [], 'NITOX': [],
        'DENO': [], 'ACTINO': [], 'ALPHA': [], 'CILIAD': [], 'Steps': []
    })
    log_messages: List[str] = field(default_factory=list)
    te_equilibrium_global: List[float] = field(default_factory=list)
    hz_mean_global: List[float] = field(default_factory=list)
    hz_var_global: List[float] = field(default_factory=list)
    collapse_fraction_global: List[float] = field(default_factory=list)


class MicrobialBloomSim:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.rng_seed)
        self.kernel = np.ones((3, 3), dtype=int)
        self.kernel[1, 1] = 0
        self.traits = self._build_traits()
        self.bacteria = np.zeros((cfg.N, cfg.N), dtype=np.int16)
        self.inert_mask, self.soil_zone, self.depth_layer = self._build_spatial_masks()
        self.cyano_protection, self.algae_protection, self.het_actino_safe_zone, self.alpha_safe_zone = self._build_protection_masks()
        self.fields = self._init_fields()
        self.metrics = Metrics()
        self.prev_fields: Dict[str, np.ndarray] = {}
        self._seed_biota()
        self.snapshot_fields()

    def _build_traits(self) -> Dict[Cell, AgentTraits]:
        return {
            Cell.CYANO: AgentTraits(800, 0.050, 0.002, 0.001, 6.5, 8.0),
            Cell.ALGAE: AgentTraits(1250, 0.060, 0.002, 0.001, 6.5, 8.0),
            Cell.HET: AgentTraits(250, 0.0005, 0.005, 0.0002, 6.5, 7.8),
            Cell.NITROSO: AgentTraits(312, 0.015, 0.0005, 0.0002, 6.5, 7.8),
            Cell.NITOX: AgentTraits(312, 0.015, 0.0002, 0.0002, 6.5, 7.8),
            Cell.DENO: AgentTraits(375, 0.015, 0.0002, 0.0005, 6.5, 7.8),
            Cell.ACTINO: AgentTraits(30, 0.00005, 0.0003, 0.0002, 6.2, 7.8),
            Cell.ALPHA: AgentTraits(50, 0.00005, 0.0003, 0.0002, 6.0, 7.8),
            Cell.CILIAD: AgentTraits(50, 0.00002, 0.0010, 0.0, 6.4, 8.0),
        }

    def _build_spatial_masks(self):
        N = self.cfg.N
        inert_mask = np.zeros((N, N), dtype=bool)
        num_inert = int(0.1 * N * N)
        inert_idx = self.rng.choice(N * N, num_inert, replace=False)
        inert_mask.flat[inert_idx] = True

        soil_zone = np.zeros((N, N), dtype=bool)
        soil_zone[115:125, :] = True
        inert_mask[soil_zone] = True

        depth_layer = np.zeros((N, N), dtype=np.int8)
        depth_layer[0:42, :] = 0
        depth_layer[42:84, :] = 1
        depth_layer[84:115, :] = 2
        depth_layer[115:125, :] = 3
        return inert_mask, soil_zone, depth_layer

    def _build_protection_masks(self):
        N = self.cfg.N
        cyano_protection = np.zeros((N, N), dtype=bool)
        algae_protection = np.zeros((N, N), dtype=bool)
        cyano_protection[52:67, 52:67] = True
        algae_protection[80:95, 80:95] = True

        het_actino_safe_zone = np.zeros((N, N), dtype=bool)
        het_actino_safe_zone[20:25, 20:25] = True
        het_actino_safe_zone[100:105, 100:105] = True

        alpha_safe_zone = np.zeros((N, N), dtype=bool)
        alpha_safe_zone[60:65, 60:65] = True
        return cyano_protection, algae_protection, het_actino_safe_zone, alpha_safe_zone

    def _init_fields(self) -> Fields:
        N = self.cfg.N
        light = np.ones((N, N))
        co2 = np.full((N, N), 0.05)
        organic = np.zeros((N, N))
        dom_refractory = np.zeros((N, N))
        oxygen = np.zeros((N, N))
        oxygen[30:42, 30:42] = 0.00005
        oxygen[93:105, 18:30] = 0.00005
        oxygen[12:24, 93:105] = 0.00005
        ammonia = np.zeros((N, N))
        ammonia[25:29, 25:29] = 0.002
        nitrite = np.zeros((N, N))
        nitrate = np.zeros((N, N))
        nitrate[37:41, 37:41] = 0.0012
        nitrate[100:104, 25:29] = 0.0008
        nitrate[18:22, 100:104] = 0.0006
        ph = np.full((N, N), 7.0)
        biofilm = np.zeros((N, N), dtype=np.int8)
        memory = np.zeros((N, N))
        micronutrient = np.full((N, N), 0.00001)
        micronutrient[25:29, 25:29] = 0.0002
        micronutrient[37:41, 37:41] = 0.0002
        micronutrient[100:104, 25:29] = 0.0002
        micronutrient[18:22, 100:104] = 0.0002
        siderophore = np.zeros((N, N))
        metal_memory = np.zeros((N, N))
        dormant_steps = np.zeros((N, N), dtype=np.int16)
        low_oxygen_steps = np.zeros((N, N), dtype=np.int16)
        te_resolved = np.zeros((N, N))
        hz_local = np.zeros((N, N))
        detection_threshold = np.full((N, N), self.cfg.detection_floor)
        collapse_mask = np.zeros((N, N), dtype=bool)

        organic[12:16, 12:16] = 0.030
        organic[55:59, 55:59] = 0.030
        organic[87:91, 87:91] = 0.030
        co2[57:62, 57:62] += 0.02
        co2[85:90, 85:90] += 0.02

        return Fields(
            light, co2, organic, dom_refractory, oxygen, ammonia, nitrite, nitrate,
            ph, biofilm, memory, micronutrient, siderophore, metal_memory,
            dormant_steps, low_oxygen_steps, te_resolved, hz_local, detection_threshold, collapse_mask,
        )

    def _seed_biota(self):
        b = self.bacteria
        b[57:62, 57:62] = Cell.CYANO
        b[85:90, 85:90] = Cell.ALGAE
        b[12:17, 12:17] = Cell.HET
        b[25:30, 25:30] = Cell.HET
        b[115:120, 0:5] = Cell.HET
        b[115:120, 120:125] = Cell.HET
        b[25, 25] = Cell.NITROSO
        b[37, 37] = Cell.DENO
        b[100, 25] = Cell.DENO
        b[18, 100] = Cell.DENO
        b[30, 30] = Cell.NITOX
        b[105, 105] = Cell.ALPHA
        b[7:12, 7:12] = Cell.CILIAD
        b[self.inert_mask] = Cell.EMPTY

    @staticmethod
    def laplacian(field: np.ndarray) -> np.ndarray:
        return (
            -4 * field
            + np.roll(field, 1, axis=0) + np.roll(field, -1, axis=0)
            + np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1)
        )

    def snapshot_fields(self):
        f = self.fields
        self.prev_fields = {name: getattr(f, name).copy() for name in FIELD_NAMES}

    def update_environment_modulators(self, t: int):
        f = self.fields
        N = self.cfg.N

        # Environmental modulation layer
        # Solar is dominant, lunar is weak, both modulate gradients rather than force behavior.
        solar = 0.5 + 0.5 * np.sin(2 * np.pi * t / 1000.0)
        lunar = 0.5 + 0.5 * np.sin(2 * np.pi * t / 4000.0)
        earth_baseline = 0.98 + 0.02 * np.cos(2 * np.pi * t / 2000.0)
        env_mod = earth_baseline * (0.80 + 0.18 * solar + 0.02 * lunar)

        # Continuous water/light attenuation with depth
        depth_axis = np.arange(N)
        depth_gradient = 1.0 / (1.0 + np.exp((depth_axis - 62.5) / 12.5))
        lateral_mod = 0.85 + 0.15 * np.cos(np.linspace(0, 2 * np.pi, N))
        light = env_mod * depth_gradient[:, None] * lateral_mod[None, :]

        # Soil blocks light almost completely
        light[self.soil_zone] *= 0.02

        # Water-column heterogeneity
        light[42:84, :] *= 0.80
        light[84:115, :] *= 0.45

        # Periodic shading / turbidity event
        if t % 1600 == 0:
            light[50:75, 50:75] *= 0.50

        f.light = np.clip(light, 0, 1.2)

        # Water and soil modulation also influence oxygen and organics passively
        f.oxygen[self.soil_zone] *= 0.90
        f.organic[self.soil_zone] += 0.0005 * (1.0 + 0.5 * lunar)

    def update_light(self, t: int):
        # Backward-compatible wrapper
        self.update_environment_modulators(t)

    def apply_scheduled_events(self, t: int):
        f = self.fields
        if t == 1600:
            f.organic += 0.005
        if t == 2400:
            f.ammonia[50:75, 50:75] += 0.005
        if t == 2640:
            f.ph[50:75, 50:75] -= 0.3
        if t % 1000 == 0:
            f.oxygen *= 0.5
            f.co2[57:62, 57:62] += 0.01
            f.co2[85:90, 85:90] += 0.01
        if t % 1000 == 500:
            f.oxygen[50:75, 50:75] += 0.002
        if t % 200 == 0:
            f.organic[20:25, 20:25] += 0.0225
            f.organic[100:105, 100:105] += 0.0225
            f.organic[self.soil_zone] += 0.015
        if t == 1600 and f.nitrate.mean() < 0.0005:
            f.nitrate[37:41, 37:41] += 0.004
            f.nitrate[95:99, 20:24] += 0.004
            f.nitrate[15:19, 95:99] += 0.004
        elif t % 2000 == 0:
            f.nitrate[37:41, 37:41] += 0.003
        if t % 600 == 0:
            f.nitrate[25:29, 25:29] *= 0.5
            f.oxygen[93:97, 93:97] *= 0.5
        if t % 60 == 0:
            f.oxygen[37:41, 37:41] *= 0.9
            f.oxygen[75:79, 75:79] *= 0.9
        if t % 100 == 0:
            f.oxygen[37:41, 37:41] *= 0.7
            f.oxygen[75:79, 75:79] *= 0.7
            f.organic[10:15, 10:15] += 0.005
            f.ammonia[22:27, 22:27] += 0.001
            f.organic[100:105, 100:105] += 0.015
            f.organic[75:80, 25:30] += 0.005
            f.ammonia[50:55, 50:55] += 0.002

    def update_fields(self, t: int):
        cfg = self.cfg
        f = self.fields
        bloom_decline = t > 2800

        f.oxygen[self.soil_zone] *= 0.1
        f.organic[self.soil_zone] += 0.001
        f.micronutrient += cfg.dt * (cfg.D_micronutrient * self.laplacian(f.micronutrient) - cfg.nutrient_sink)
        f.micronutrient += f.ammonia * 0.001
        f.micronutrient = np.clip(f.micronutrient, 0, 0.001)

        f.dom_refractory = np.clip(f.organic * 0.5, 0, 1.0)
        f.organic -= f.dom_refractory * 0.15
        f.organic[~self.soil_zone] += 0.0005

        carbon_sink = np.maximum(0, f.co2 - 0.1) * 0.01
        f.co2 -= carbon_sink

        D_oxygen_eff = cfg.D_oxygen * (1 - 0.2 * f.biofilm)
        D_nitrate_eff = cfg.D_nitrate * 5 if t < 1600 else cfg.D_nitrate

        f.co2 += cfg.dt * (cfg.D_co2 * self.laplacian(f.co2) + cfg.co2_replenish - cfg.nutrient_sink)
        f.organic += cfg.dt * (cfg.D_organic * (1 - 0.2 * f.biofilm) * self.laplacian(f.organic) - cfg.decay_organic * f.organic - cfg.nutrient_sink)
        f.ammonia += cfg.dt * (cfg.D_ammonia * (1 - 0.2 * f.biofilm) * self.laplacian(f.ammonia) - cfg.decay_ammonia * f.ammonia - cfg.nutrient_sink)
        f.nitrite += cfg.dt * (cfg.D_nitrite * (1 - 0.2 * f.biofilm) * self.laplacian(f.nitrite) - cfg.decay_nitrite * f.nitrite - cfg.nutrient_sink)
        f.nitrate += cfg.dt * (D_nitrate_eff * self.laplacian(f.nitrate) - cfg.decay_nitrate * f.nitrate - cfg.nutrient_sink)
        f.oxygen += cfg.dt * (D_oxygen_eff * self.laplacian(f.oxygen) - cfg.decay_oxygen * f.oxygen + cfg.oxygen_trickle - cfg.nutrient_sink)

        if t < 800:
            f.oxygen += 0.00005

        f.ph += cfg.dt * (
            cfg.D_ph * self.laplacian(f.ph)
            + 0.05 * (f.co2 - 0.05)
            - 0.1 * f.ammonia
            + 0.15 * f.nitrate
            - 0.025 * (f.ph - cfg.neutral_ph)
        )
        if bloom_decline:
            f.ph -= 0.1

        f.ammonia[self.soil_zone] += 0.000002
        f.nitrite[self.soil_zone] += 0.00005
        f.nitrate[self.soil_zone] += 0.0001

        f.co2 = np.clip(f.co2, 0, None)
        f.organic = np.clip(f.organic, 0, 5)
        f.ammonia = np.clip(f.ammonia, 0, 5)
        f.nitrite = np.clip(f.nitrite, 0, 5)
        f.nitrate = np.clip(f.nitrate, 0, 0.005 if t < 2000 else 0.002)
        f.oxygen = np.clip(f.oxygen, 0, 0.05)
        f.ph = np.clip(f.ph, 6.5, 7.5)

    def update_biofilm(self):
        new_biofilm = np.zeros_like(self.fields.biofilm)
        for cell_type in ACTIVE_CELLS:
            mask = (self.bacteria == cell_type).astype(int)
            neighbors = convolve2d(mask, self.kernel, mode='same', boundary='wrap')
            new_biofilm = np.where(mask.astype(bool) & (neighbors >= 3), 1, new_biofilm)
        total = int(new_biofilm.sum())
        if total > 0.10 * self.cfg.N * self.cfg.N:
            death_chance = self.rng.random(new_biofilm.shape)
            new_biofilm = np.where((new_biofilm == 1) & (death_chance < 0.05), 0, new_biofilm)
        self.fields.biofilm = new_biofilm.astype(np.int8)

    def spread_phase(self, t: int):
        f = self.fields
        old = self.bacteria
        new = old.copy()
        empty = (old == Cell.EMPTY) & (~self.inert_mask)
        chance_map = self.rng.random(old.shape)
        biofilm_bonus = np.where(f.biofilm == 1, 1.1, 1.0)

        counts = {cell: int(np.sum(old == cell)) for cell in self.traits}
        limits = {cell: max(0, self.traits[cell].spread_cap - counts[cell]) for cell in self.traits}
        cyano_algae_neighbors = convolve2d(np.isin(old, [Cell.CYANO, Cell.ALGAE]).astype(int), self.kernel, mode='same', boundary='wrap')
        nitrifier_neighbors = convolve2d(np.isin(old, [Cell.NITROSO, Cell.NITOX]).astype(int), self.kernel, mode='same', boundary='wrap')
        local_density = convolve2d((old != Cell.EMPTY).astype(int), self.kernel, mode='same', boundary='wrap') / 8.0
        density_penalty = np.clip(1.0 - local_density, 0.05, 1.0)
        memory_penalty = np.clip(1 - f.memory, 0.1, 1.0)

        def quorum(cell_type: Cell) -> np.ndarray:
            return convolve2d((old == cell_type).astype(int), self.kernel, mode='same', boundary='wrap')

        cy_q = quorum(Cell.CYANO)
        al_q = quorum(Cell.ALGAE)
        ht_q = quorum(Cell.HET)
        dn_q = quorum(Cell.DENO)

        cyano_quorum = np.clip(cy_q / 5.0, 0.0, 1.5)
        algae_quorum = np.clip(al_q / 5.0, 0.0, 1.5)
        het_quorum = np.clip(ht_q / 5.0, 0.0, 1.5)
        deno_quorum = np.clip(dn_q / 5.0, 0.0, 1.5)

        # CYANO
        cyano_spread = empty & (f.co2 > self.traits[Cell.CYANO].growth_threshold) & (~self.soil_zone)
        cy_mult = self.traits[Cell.CYANO].spread_chance * memory_penalty * f.light * np.minimum(f.oxygen * 20, 2.0) * biofilm_bonus
        cy_mult *= density_penalty * (1.0 - 0.5 * np.clip(cyano_quorum, 0.0, 1.0))
        cyano_spread &= chance_map < cy_mult
        if t < 3800:
            cyano_spread &= ~self.het_actino_safe_zone & ~self.alpha_safe_zone
        self._limit_and_apply(new, cyano_spread, Cell.CYANO, limits[Cell.CYANO])

        # ALGAE
        algae_spread = empty & (f.co2 > self.traits[Cell.ALGAE].growth_threshold) & (f.light > 0.6) & (~self.soil_zone)
        al_mult = self.traits[Cell.ALGAE].spread_chance * memory_penalty * f.light * np.minimum(f.oxygen * 20, 2.0) * biofilm_bonus
        al_mult *= density_penalty * (1.0 - 0.5 * np.clip(algae_quorum, 0.0, 1.0))
        algae_spread &= chance_map < al_mult
        if t < 3800:
            algae_spread &= ~self.het_actino_safe_zone & ~self.alpha_safe_zone
        self._limit_and_apply(new, algae_spread, Cell.ALGAE, limits[Cell.ALGAE])

        # HET
        het_spread = empty & (f.organic > self.traits[Cell.HET].growth_threshold) & (f.light < 0.7)
        ht_mult = self.traits[Cell.HET].spread_chance * biofilm_bonus * memory_penalty * density_penalty
        ht_mult *= (1.0 + 0.3 * np.clip(het_quorum, 0.0, 1.0))
        het_spread &= chance_map < ht_mult
        self._limit_and_apply(new, het_spread, Cell.HET, limits[Cell.HET])

        # NITROSO
        nitroso_spread = empty & (f.ammonia > self.traits[Cell.NITROSO].growth_threshold) & (f.nitrite < 0.005)
        nts_mult = self.traits[Cell.NITROSO].spread_chance * np.minimum(f.oxygen * 100, 1.0) * biofilm_bonus * density_penalty
        nitroso_spread &= chance_map < nts_mult
        self._limit_and_apply(new, nitroso_spread, Cell.NITROSO, limits[Cell.NITROSO])

        # NITOX
        nitox_spread = empty & (f.nitrite > self.traits[Cell.NITOX].growth_threshold) & (f.oxygen < 0.01)
        ntx_mult = self.traits[Cell.NITOX].spread_chance * np.minimum(f.oxygen * 100, 1.0) * biofilm_bonus * density_penalty
        nitox_spread &= chance_map < ntx_mult
        self._limit_and_apply(new, nitox_spread, Cell.NITOX, limits[Cell.NITOX])

        # DENO
        deno_spread = empty & (f.nitrate > self.traits[Cell.DENO].growth_threshold) & (f.oxygen < 0.004)
        dn_mult = self.traits[Cell.DENO].spread_chance * np.where(nitrifier_neighbors >= 2, 1.2, 1.0) * density_penalty
        dn_mult *= (1.0 + 0.6 * np.clip(deno_quorum, 0.0, 1.0))
        deno_spread &= chance_map < dn_mult
        self._limit_and_apply(new, deno_spread, Cell.DENO, limits[Cell.DENO])

        # ACTINO
        actino_inhibition = np.clip(1 - (counts[Cell.CYANO] + counts[Cell.ALGAE]) / (self.cfg.N * self.cfg.N * 0.05), 0.0, 1.0)
        actino_spread = empty & (f.organic > self.traits[Cell.ACTINO].growth_threshold)
        actino_spread &= chance_map < (self.traits[Cell.ACTINO].spread_chance * actino_inhibition * density_penalty)
        self._limit_and_apply(new, actino_spread, Cell.ACTINO, limits[Cell.ACTINO])

        # ALPHA
        alpha_modifier = np.clip(1 + (f.ammonia.mean() + f.nitrite.mean()) * 600, 0, 5)
        alpha_spread = empty & (f.organic > self.traits[Cell.ALPHA].growth_threshold) & (~self.soil_zone)
        alpha_spread &= chance_map < (self.traits[Cell.ALPHA].spread_chance * alpha_modifier * density_penalty)
        self._limit_and_apply(new, alpha_spread, Cell.ALPHA, limits[Cell.ALPHA])

        # CILIAD
        ciliad_spread = empty & (f.organic > self.traits[Cell.CILIAD].growth_threshold) & (cyano_algae_neighbors >= 1)
        ciliad_spread &= chance_map < (self.traits[Cell.CILIAD].spread_chance * density_penalty)
        self._limit_and_apply(new, ciliad_spread, Cell.CILIAD, limits[Cell.CILIAD])

        self.bacteria = new
        self.bacteria[self.inert_mask] = Cell.EMPTY

    def _limit_and_apply(self, grid: np.ndarray, mask: np.ndarray, cell_type: Cell, limit: int):
        ys, xs = np.where(mask)
        if len(ys) == 0 or limit <= 0:
            return
        if len(ys) > limit:
            idx = self.rng.choice(len(ys), limit, replace=False)
            ys, xs = ys[idx], xs[idx]
        grid[ys, xs] = cell_type

    def metabolism_phase(self):
        cfg = self.cfg
        f = self.fields
        new = self.bacteria.copy()
        prey_neighbors = convolve2d(np.isin(self.bacteria, [Cell.CYANO, Cell.ALGAE]).astype(int), self.kernel, mode='same', boundary='wrap')
        nitrifier_neighbors = convolve2d(np.isin(self.bacteria, [Cell.NITROSO, Cell.NITOX]).astype(int), self.kernel, mode='same', boundary='wrap')

        for y in range(cfg.N):
            for x in range(cfg.N):
                if self.inert_mask[y, x]:
                    continue
                cell = Cell(int(self.bacteria[y, x]))
                if cell == Cell.EMPTY:
                    continue

                if cell in REACTIVATION_MAP:
                    # Dormancy hysteresis: require sustained conditions to reactivate or die.
                    f.dormant_steps[y, x] += 1
                    if f.dormant_steps[y, x] > cfg.max_dormant_steps:
                        new[y, x] = Cell.EMPTY
                    elif (
                        f.co2[y, x] > 0.0025
                        and f.oxygen[y, x] < cfg.reactivation_oxygen_threshold
                        and f.light[y, x] > 0.6
                        and f.dormant_steps[y, x] >= 3
                    ):
                        new[y, x] = REACTIVATION_MAP[cell]
                        f.dormant_steps[y, x] = 0
                    continue

                traits = self.traits.get(cell)
                if traits and not (traits.ph_min <= f.ph[y, x] <= traits.ph_max):
                    new[y, x] = Cell.EMPTY
                    continue

                threshold = f.detection_threshold[y, x]

                if cell == Cell.CYANO:
                    # Sustained stress required for dormancy rather than instant flicker.
                    cy_stress = (f.oxygen[y, x] > cfg.dormant_oxygen_trigger and f.light[y, x] > 0.65) or (f.co2[y, x] < 0.0015)
                    if cy_stress:
                        f.dormant_steps[y, x] += 1
                        if f.dormant_steps[y, x] > 5:
                            new[y, x] = Cell.DORMANT_CYANO
                            f.dormant_steps[y, x] = 0
                    else:
                        f.dormant_steps[y, x] = max(0, f.dormant_steps[y, x] - 1)
                        if f.co2[y, x] > cfg.photo_rate * f.light[y, x] and threshold < f.co2[y, x]:
                            if (f.ammonia[y, x] > 0.0002) and (f.nitrate[y, x] > 0.0005):
                                f.co2[y, x] -= cfg.photo_rate * f.light[y, x]
                                f.organic[y, x] += cfg.sugar_yield_cyano * f.light[y, x]
                                f.oxygen[y, x] += 0.05 * f.light[y, x]
                            # Dark/low-light maintenance respiration
                            elif f.light[y, x] < 0.2 and f.organic[y, x] > 0.001:
                                f.organic[y, x] -= 0.0005
                                f.oxygen[y, x] -= 0.0002
                                f.co2[y, x] += 0.0002
                    if f.co2[y, x] < traits.survival_threshold:
                        new[y, x] = Cell.EMPTY

                elif cell == Cell.ALGAE:
                    alg_stress = (f.oxygen[y, x] > cfg.dormant_oxygen_trigger and f.light[y, x] > 0.65) or (f.co2[y, x] < 0.0015)
                    if alg_stress:
                        f.dormant_steps[y, x] += 1
                        if f.dormant_steps[y, x] > 5:
                            new[y, x] = Cell.DORMANT_ALGAE
                            f.dormant_steps[y, x] = 0
                    else:
                        f.dormant_steps[y, x] = max(0, f.dormant_steps[y, x] - 1)
                        if f.co2[y, x] > cfg.photo_rate * f.light[y, x] and threshold < f.co2[y, x]:
                            if (f.ammonia[y, x] > 0.0002) and (f.nitrate[y, x] > 0.0005):
                                boost = min(f.ammonia[y, x] * 50, 1.5)
                                f.co2[y, x] -= cfg.photo_rate * f.light[y, x]
                                f.organic[y, x] += cfg.sugar_yield_algae * f.light[y, x] * boost
                                f.oxygen[y, x] += 0.05 * f.light[y, x]
                    if f.co2[y, x] < traits.survival_threshold:
                        new[y, x] = Cell.EMPTY

                elif cell == Cell.HET:
                    if f.organic[y, x] < 0.001 and self.rng.random() < 0.5:
                        new[y, x] = Cell.EMPTY
                    elif f.organic[y, x] > cfg.respiration_rate and f.oxygen[y, x] > traits.survival_threshold and threshold < f.organic[y, x]:
                        f.organic[y, x] -= cfg.respiration_rate
                        f.oxygen[y, x] -= 0.006
                        f.co2[y, x] += 0.0005
                        f.ammonia[y, x] += cfg.ammonia_release
                    elif f.organic[y, x] > 0.002 and f.oxygen[y, x] <= traits.survival_threshold and f.nitrate[y, x] > 0.0002:
                        # weak fallback anaerobic use
                        f.organic[y, x] -= 0.002
                        f.nitrate[y, x] -= 0.0002
                        f.co2[y, x] += 0.0003
                        f.ammonia[y, x] += 0.001

                elif cell == Cell.NITROSO:
                    if f.ammonia[y, x] > cfg.oxidation_rate and f.oxygen[y, x] > 0.00003 and threshold < f.ammonia[y, x]:
                        f.ammonia[y, x] -= cfg.oxidation_rate
                        f.oxygen[y, x] -= 0.002
                        f.nitrite[y, x] += 0.015
                        f.nitrate[y, x] += 0.003
                    if f.ammonia[y, x] < traits.survival_threshold:
                        new[y, x] = Cell.EMPTY

                elif cell == Cell.NITOX:
                    if f.nitrite[y, x] > traits.growth_threshold and f.oxygen[y, x] > 0.00002 and threshold < f.nitrite[y, x]:
                        f.nitrite[y, x] -= 0.002
                        f.oxygen[y, x] -= 0.002
                        f.nitrate[y, x] += 0.700
                    if f.nitrite[y, x] < traits.survival_threshold:
                        new[y, x] = Cell.EMPTY

                elif cell == Cell.DENO:
                    # Slightly widened oxygen refuge with hysteresis
                    if f.oxygen[y, x] > 0.001:
                        f.dormant_steps[y, x] += 1
                        if f.dormant_steps[y, x] > 3:
                            new[y, x] = Cell.DORMANT_DENO
                            f.dormant_steps[y, x] = 0
                    else:
                        f.dormant_steps[y, x] = max(0, f.dormant_steps[y, x] - 1)
                        if f.nitrate[y, x] > traits.growth_threshold and threshold < f.nitrate[y, x]:
                            consumption = 0.0003 if self.depth_layer[y, x] == 3 else 0.0005
                            f.nitrate[y, x] -= consumption
                            f.co2[y, x] = max(0.0, f.co2[y, x] - 0.001)
                            f.oxygen[y, x] += 0.0005
                        elif self.rng.random() < (1.0 if nitrifier_neighbors[y, x] < 2 else 0.5):
                            new[y, x] = Cell.EMPTY

                elif cell == Cell.ACTINO:
                    if f.organic[y, x] < traits.survival_threshold:
                        new[y, x] = Cell.EMPTY

                elif cell == Cell.ALPHA:
                    if f.organic[y, x] < traits.survival_threshold:
                        new[y, x] = Cell.EMPTY

                elif cell == Cell.CILIAD:
                    if f.ph[y, x] < 6.4 or f.oxygen[y, x] < 0.00003:
                        new[y, x] = Cell.EMPTY
                    elif prey_neighbors[y, x] >= 2 and self.rng.random() < 0.03:
                        prey_region = np.zeros((cfg.N, cfg.N), dtype=bool)
                        y0, y1 = max(0, y - 1), min(cfg.N, y + 2)
                        x0, x1 = max(0, x - 1), min(cfg.N, x + 2)
                        prey_region[y0:y1, x0:x1] = np.isin(self.bacteria[y0:y1, x0:x1], [Cell.CYANO, Cell.ALGAE])
                        py, px = np.where(prey_region)
                        if len(py) > 0:
                            idx = self.rng.integers(len(py))
                            new[py[idx], px[idx]] = Cell.EMPTY
                            f.organic[y, x] += 0.007
                            f.ammonia[y, x] += 0.00005
                            f.nitrate[y, x] += 0.0005
                            f.oxygen[y, x] -= 0.001

        self.bacteria = new
        self.bacteria[self.inert_mask] = Cell.EMPTY

    def update_te_diagnostics(self):
        cfg = self.cfg
        f = self.fields

        delta_maps = {}
        total_delta = np.zeros((cfg.N, cfg.N))
        for name in FIELD_NAMES:
            current = getattr(f, name)
            prev = self.prev_fields[name]
            delta = np.abs(current - prev)
            if name == 'ph':
                delta = delta * 0.2
            delta_maps[name] = delta
            total_delta += delta

        noise_floor = np.mean([np.std(delta_maps[name]) for name in FIELD_NAMES])
        threshold = max(cfg.detection_floor, noise_floor)
        f.detection_threshold = np.full((cfg.N, cfg.N), threshold)
        f.detection_threshold *= (1 + cfg.hardening_gain * np.clip(f.memory, 0, 2))

        detectable = total_delta > f.detection_threshold
        collapse_mask = total_delta > (cfg.collapse_gain * np.maximum(f.detection_threshold, cfg.equilibrium_epsilon))
        resolved = total_delta * detectable * (~collapse_mask)

        # Environment-driven local Hz measurement from gradient intensity, not assigned constants.
        env_gradient = (
            np.abs(f.light - np.roll(f.light, 1, axis=0))
            + np.abs(f.oxygen - np.roll(f.oxygen, 1, axis=1))
            + np.abs(f.organic - np.roll(f.organic, 1, axis=0))
            + np.abs(f.ammonia - np.roll(f.ammonia, 1, axis=1))
        )

        f.te_resolved = resolved
        f.collapse_mask = collapse_mask
        f.hz_local = (resolved + 0.1 * env_gradient) / max(cfg.dt, cfg.equilibrium_epsilon)
        f.memory += cfg.memory_gain * (resolved > 0).astype(float)
        f.memory -= 0.01 * (~detectable).astype(float)
        f.memory = np.clip(f.memory, 0.0, 5.0)

        self.metrics.hz_mean_global.append(float(np.mean(f.hz_local)))
        self.metrics.hz_var_global.append(float(np.var(f.hz_local)))
        self.metrics.collapse_fraction_global.append(float(np.mean(f.collapse_mask)))
        self.metrics.te_equilibrium_global.append(self.compute_te_equilibrium())

    def compute_te_equilibrium(self, s_mask: np.ndarray | None = None) -> float:
        cfg = self.cfg
        te = self.fields.te_resolved
        te_total = float(np.sum(te))
        if te_total <= cfg.equilibrium_epsilon:
            return 0.0

        if s_mask is None:
            s_mask = self.bacteria != Cell.EMPTY

        te_s = float(np.sum(te[s_mask]))
        te_n = max(0.0, te_total - te_s)
        p_s = te_s / (te_total + cfg.equilibrium_epsilon)
        p_n = te_n / (te_total + cfg.equilibrium_epsilon)
        p_c = 1.0 - abs(p_s - p_n)
        te_eq = 1.0 - (abs(p_s - p_n) + abs(p_s - p_c) + abs(p_n - p_c)) / 2.0
        return float(np.clip(te_eq, 0.0, 1.0))

    def log_state(self, t: int):
        if t not in self.cfg.graph_steps:
            return
        f = self.fields
        msg = (
            f"Step {t}: CYANO={np.sum(self.bacteria == Cell.CYANO)}, "
            f"ALGAE={np.sum(self.bacteria == Cell.ALGAE)}, "
            f"HET={np.sum(self.bacteria == Cell.HET)}, "
            f"NITROSO={np.sum(self.bacteria == Cell.NITROSO)}, "
            f"NITOX={np.sum(self.bacteria == Cell.NITOX)}, "
            f"DENO={np.sum(self.bacteria == Cell.DENO)}, "
            f"ACTINO={np.sum(self.bacteria == Cell.ACTINO)}, "
            f"ALPHA={np.sum(self.bacteria == Cell.ALPHA)}, "
            f"CILIAD={np.sum(self.bacteria == Cell.CILIAD)}, "
            f"CO2={f.co2.mean():.4f}, Organic={f.organic.mean():.4f}, NH3={f.ammonia.mean():.4f}, "
            f"NO2-={f.nitrite.mean():.4f}, NO3-={f.nitrate.mean():.4f}, O2={f.oxygen.mean():.4f}, pH={f.ph.mean():.2f}, "
            f"Hz_mean={np.mean(f.hz_local):.4f}, TE_eq={self.metrics.te_equilibrium_global[-1]:.4f}, Collapse={np.mean(f.collapse_mask):.4f}"
        )
        self.metrics.log_messages.append(msg)
        print(msg)

        for label, cell in [('CYANO', Cell.CYANO), ('ALGAE', Cell.ALGAE), ('HET', Cell.HET), ('NITROSO', Cell.NITROSO),
                            ('NITOX', Cell.NITOX), ('DENO', Cell.DENO), ('ACTINO', Cell.ACTINO), ('ALPHA', Cell.ALPHA), ('CILIAD', Cell.CILIAD)]:
            self.metrics.graph_data[label].append(int(np.sum(self.bacteria == cell)))
        self.metrics.graph_data['Steps'].append(t)

    def run(self):
        for t in range(self.cfg.timesteps):
            self.update_light(t)
            self.apply_scheduled_events(t)
            self.update_fields(t)
            self.update_biofilm()
            self.spread_phase(t)
            self.metabolism_phase()
            self.update_te_diagnostics()
            self.log_state(t)
            self.snapshot_fields()
        return self

    def save_logs(self, path: str = 'simulation_logs.txt'):
        with open(path, 'w', encoding='utf-8') as f:
            for msg in self.metrics.log_messages:
                f.write(msg + '\n')

    def plot_population_dynamics(self, path: str = 'population_dynamics.png'):
        plt.figure(figsize=(10, 6))
        for microbe in ['CYANO', 'ALGAE', 'HET', 'NITROSO', 'NITOX', 'DENO', 'ACTINO', 'ALPHA', 'CILIAD']:
            plt.plot(self.metrics.graph_data['Steps'], self.metrics.graph_data[microbe], label=microbe, marker='o')
        plt.xlabel('Timestep')
        plt.ylabel('Population')
        plt.title('Microbe Population Dynamics Over Time')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(path)
        plt.show()

    def plot_te_metrics(self):
        steps = list(range(len(self.metrics.te_equilibrium_global)))
        plt.figure(figsize=(10, 5))
        plt.plot(steps, self.metrics.te_equilibrium_global, label='TE equilibrium')
        plt.plot(steps, self.metrics.hz_mean_global, label='Mean local Hz')
        plt.plot(steps, self.metrics.collapse_fraction_global, label='Collapse fraction')
        plt.xlabel('Timestep')
        plt.ylabel('Metric value')
        plt.title('TE / Resolution Diagnostics')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    sim = MicrobialBloomSim(SimConfig()).run()
    sim.save_logs()
    sim.plot_population_dynamics()
    sim.plot_te_metrics()
