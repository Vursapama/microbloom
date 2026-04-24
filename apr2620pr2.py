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

FIELD_NAMES = (
    "co2",
    "labile",
    "refractory",
    "inhibitory",
    "oxygen",
    "ammonia",
    "nitrite",
    "nitrate",
    "phosphate",
    "ph",
)


@dataclass
class SimConfig:
    N: int = 125
    timesteps: int = 8000
    dt: float = 0.01
    rng_seed: int = 42
    graph_steps: Tuple[int, ...] = (0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 7999)

    D_co2: float = 0.05
    D_labile: float = 0.03
    D_refractory: float = 0.006
    D_inhibitory: float = 0.015
    D_ammonia: float = 0.008
    D_oxygen: float = 0.02
    D_nitrite: float = 0.01
    D_nitrate: float = 0.001
    D_phosphate: float = 0.006
    D_ph: float = 0.0005
    D_micronutrient: float = 0.01

    decay_labile: float = 0.002
    decay_refractory: float = 0.0001
    decay_inhibitory: float = 0.0005
    decay_ammonia: float = 0.000005
    decay_oxygen: float = 0.00001
    decay_nitrite: float = 0.000005
    decay_nitrate: float = 0.0
    decay_phosphate: float = 0.000002
    nutrient_sink: float = 0.000005
    oxygen_trickle: float = 0.00002
    co2_replenish: float = 0.003

    photo_rate: float = 0.003
    respiration_rate: float = 0.0065
    oxidation_rate: float = 0.0015
    ammonia_release: float = 0.0078
    sugar_yield_cyano: float = 0.3
    sugar_yield_algae: float = 0.4

    dormant_oxygen_trigger: float = 0.0005
    reactivation_oxygen_threshold: float = 0.001
    max_dormant_steps: int = 80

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
    labile: np.ndarray
    refractory: np.ndarray
    inhibitory: np.ndarray
    oxygen: np.ndarray
    ammonia: np.ndarray
    nitrite: np.ndarray
    nitrate: np.ndarray
    phosphate: np.ndarray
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
    graph_data: Dict[str, List[float]] = field(
        default_factory=lambda: {
            "CYANO": [],
            "ALGAE": [],
            "HET": [],
            "NITROSO": [],
            "NITOX": [],
            "DENO": [],
            "ACTINO": [],
            "ALPHA": [],
            "CILIAD": [],
            "Steps": [],
        }
    )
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
            Cell.CYANO: AgentTraits(5000, 0.048, 0.0018, 0.0007, 6.3, 8.1),
            Cell.ALGAE: AgentTraits(5000, 0.060, 0.002, 0.001, 6.5, 8.0),
            Cell.HET: AgentTraits(5000, 0.0018, 0.0010, 0.0002, 6.5, 7.8),
            Cell.NITROSO: AgentTraits(5000, 0.0042, 0.0005, 0.0002, 6.5, 7.8),
            Cell.NITOX: AgentTraits(5000, 0.020, 0.0002, 0.0002, 6.5, 7.8),
            Cell.DENO: AgentTraits(5000, 0.0035, 0.0002, 0.0005, 6.5, 7.8),
            Cell.ACTINO: AgentTraits(5000, 0.00010, 0.0020, 0.0002, 6.2, 7.8),
            Cell.ALPHA: AgentTraits(5000, 0.00001, 0.0003, 0.0002, 6.0, 7.8),
            Cell.CILIAD: AgentTraits(5000, 0.00002, 0.0010, 0.0, 6.4, 8.0),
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
        labile = np.full((N, N), 0.0002)
        refractory = np.full((N, N), 0.0005)
        inhibitory = np.zeros((N, N))
        oxygen = np.zeros((N, N))
        oxygen[30:42, 30:42] = 0.00005
        oxygen[93:105, 18:30] = 0.00005
        oxygen[12:24, 93:105] = 0.00005

        ammonia = np.full((N, N), 0.00005)
        ammonia[25:29, 25:29] = 0.002

        nitrite = np.full((N, N), 0.000005)
        nitrate = np.full((N, N), 0.0002)
        nitrate[37:41, 37:41] = 0.0012
        nitrate[100:104, 25:29] = 0.0008
        nitrate[18:22, 100:104] = 0.0006

        phosphate = np.full((N, N), 0.00008)
        phosphate[115:125, :] += 0.0003
        phosphate[50:60, 50:60] += 0.0002
        phosphate[80:90, 80:90] += 0.0002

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

        labile[12:16, 12:16] += 0.018
        refractory[12:16, 12:16] += 0.012
        labile[55:59, 55:59] += 0.018
        refractory[55:59, 55:59] += 0.012
        labile[87:91, 87:91] += 0.018
        refractory[87:91, 87:91] += 0.012
        co2[57:62, 57:62] += 0.02
        co2[85:90, 85:90] += 0.02

        return Fields(
            light,
            co2,
            labile,
            refractory,
            inhibitory,
            oxygen,
            ammonia,
            nitrite,
            nitrate,
            phosphate,
            ph,
            biofilm,
            memory,
            micronutrient,
            siderophore,
            metal_memory,
            dormant_steps,
            low_oxygen_steps,
            te_resolved,
            hz_local,
            detection_threshold,
            collapse_mask,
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
            + np.roll(field, 1, axis=0)
            + np.roll(field, -1, axis=0)
            + np.roll(field, 1, axis=1)
            + np.roll(field, -1, axis=1)
        )

    def snapshot_fields(self):
        f = self.fields
        self.prev_fields = {name: getattr(f, name).copy() for name in FIELD_NAMES}

    def update_environment_modulators(self, t: int):
        f = self.fields
        N = self.cfg.N

        solar = 0.5 + 0.5 * np.sin(2 * np.pi * t / 1000.0)
        lunar = 0.5 + 0.5 * np.sin(2 * np.pi * t / 4000.0)
        earth_baseline = 0.98 + 0.02 * np.cos(2 * np.pi * t / 2000.0)
        env_mod = earth_baseline * (0.80 + 0.18 * solar + 0.02 * lunar)

        depth_axis = np.arange(N)
        depth_gradient = 1.0 / (1.0 + np.exp((depth_axis - 62.5) / 12.5))
        lateral_mod = 0.85 + 0.15 * np.cos(np.linspace(0, 2 * np.pi, N))
        light = env_mod * depth_gradient[:, None] * lateral_mod[None, :]

        light[self.soil_zone] *= 0.02
        light[42:84, :] *= 0.80
        light[84:115, :] *= 0.45

        if t % 1600 == 0:
            light[50:75, 50:75] *= 0.50

        f.light = np.clip(light, 0, 1.2)

        f.oxygen[self.soil_zone] *= 0.90
        f.refractory[self.soil_zone] += 0.0005 * (1.0 + 0.5 * lunar)
        f.phosphate[self.soil_zone] += 0.00001 * (1.0 + 0.5 * lunar)

    def update_light(self, t: int):
        self.update_environment_modulators(t)

    def apply_scheduled_events(self, t: int):
        f = self.fields
        if t == 1600:
            f.labile += 0.003
            f.refractory += 0.002
            f.phosphate += 0.00002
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
            f.labile[20:25, 20:25] += 0.012
            f.refractory[20:25, 20:25] += 0.0105
            f.phosphate[20:25, 20:25] += 0.00003
            f.labile[100:105, 100:105] += 0.012
            f.refractory[100:105, 100:105] += 0.0105
            f.phosphate[100:105, 100:105] += 0.00003
            f.refractory[self.soil_zone] += 0.015
            f.phosphate[self.soil_zone] += 0.00003
        if t == 1600 and f.nitrate.mean() < 0.0005:
            f.nitrate[37:41, 37:41] += 0.004
            f.nitrate[95:99, 20:24] += 0.004
            f.nitrate[15:19, 95:99] += 0.004
        elif t % 2000 == 0:
            f.nitrate[37:41, 37:41] += 0.003

    def update_fields(self, t: int):
        cfg = self.cfg
        f = self.fields
        bloom_decline = t > 2800

        f.oxygen[self.soil_zone] *= 0.1
        f.refractory[self.soil_zone] += 0.001
        f.phosphate[self.soil_zone] += 0.000002

        f.micronutrient += cfg.dt * (
            cfg.D_micronutrient * self.laplacian(f.micronutrient) - cfg.nutrient_sink
        )
        f.micronutrient += f.ammonia * 0.001
        f.micronutrient = np.clip(f.micronutrient, 0, 0.001)

        aging = 0.0015 * f.labile
        f.labile -= aging
        f.refractory += aging

        passive_resolve = 0.0003 * f.refractory
        f.refractory -= passive_resolve
        f.labile += passive_resolve

        f.labile += 0.0002
        f.inhibitory *= 1.0 - cfg.decay_inhibitory

        carbon_sink = np.maximum(0, f.co2 - 0.1) * 0.01
        f.co2 -= carbon_sink

        D_oxygen_eff = cfg.D_oxygen * (1 - 0.2 * f.biofilm)
        D_nitrate_eff = cfg.D_nitrate * 5 if t < 1600 else cfg.D_nitrate
        retention = np.where(self.depth_layer == 3, 0.5, 1.0)

        f.co2 += cfg.dt * (
            cfg.D_co2 * self.laplacian(f.co2) + cfg.co2_replenish - cfg.nutrient_sink
        )
        f.labile += cfg.dt * (
            cfg.D_labile * (1 - 0.2 * f.biofilm) * self.laplacian(f.labile)
            - cfg.decay_labile * f.labile
            - cfg.nutrient_sink
        )
        f.refractory += cfg.dt * (
            cfg.D_refractory * self.laplacian(f.refractory)
            - cfg.decay_refractory * f.refractory
        )
        f.inhibitory += cfg.dt * (cfg.D_inhibitory * self.laplacian(f.inhibitory))
        f.ammonia += cfg.dt * (
            cfg.D_ammonia * (1 - 0.2 * f.biofilm) * self.laplacian(f.ammonia)
            - cfg.decay_ammonia * f.ammonia
            - cfg.nutrient_sink
        )
        f.nitrite += cfg.dt * (
            cfg.D_nitrite * (1 - 0.2 * f.biofilm) * self.laplacian(f.nitrite)
            - cfg.decay_nitrite * f.nitrite
            - cfg.nutrient_sink
        )
        f.nitrate += cfg.dt * (
            D_nitrate_eff * retention * self.laplacian(f.nitrate)
            - cfg.decay_nitrate * f.nitrate
            - cfg.nutrient_sink
        )
        f.phosphate += cfg.dt * (
            cfg.D_phosphate * self.laplacian(f.phosphate)
            - cfg.decay_phosphate * f.phosphate
        )
        f.oxygen += cfg.dt * (
            D_oxygen_eff * self.laplacian(f.oxygen)
            - cfg.decay_oxygen * f.oxygen
            + cfg.oxygen_trickle
            - cfg.nutrient_sink
        )

        if t < 800:
            f.oxygen += 0.00005

        f.ph += cfg.dt * (
            cfg.D_ph * self.laplacian(f.ph)
            + 0.05 * (f.co2 - 0.05)
            - 0.1 * f.ammonia
            + 0.10 * f.nitrate
            + 0.03 * f.inhibitory
            - 0.025 * (f.ph - cfg.neutral_ph)
        )
        if bloom_decline:
            f.ph -= 0.1

        f.ammonia[self.soil_zone] += 0.000002
        f.nitrite[self.soil_zone] += 0.00005
        f.nitrate[self.soil_zone] += 0.0001
        f.phosphate[self.soil_zone] += 0.000001

        f.co2 = np.clip(f.co2, 0, None)
        f.labile = np.clip(f.labile, 0, 5)
        f.refractory = np.clip(f.refractory, 0, 5)
        f.inhibitory = np.clip(f.inhibitory, 0, 5)
        f.ammonia = np.clip(f.ammonia, 0, 5)
        f.nitrite = np.clip(f.nitrite, 0, 5)
        f.nitrate = np.clip(f.nitrate, 0, 0.01)
        f.phosphate = np.clip(f.phosphate, 0, 0.01)
        f.oxygen = np.clip(f.oxygen, 0, 0.05)
        f.ph = np.clip(f.ph, 6.5, 7.5)

    def update_biofilm(self):
        new_biofilm = np.zeros_like(self.fields.biofilm)
        for cell_type in ACTIVE_CELLS:
            mask = (self.bacteria == cell_type).astype(int)
            neighbors = convolve2d(mask, self.kernel, mode="same", boundary="wrap")
            new_biofilm = np.where(mask.astype(bool) & (neighbors >= 3), 1, new_biofilm)
        total = int(new_biofilm.sum())
        if total > 0.10 * self.cfg.N * self.cfg.N:
            death_chance = self.rng.random(new_biofilm.shape)
            new_biofilm = np.where((new_biofilm == 1) & (death_chance < 0.05), 0, new_biofilm)
        self.fields.biofilm = new_biofilm.astype(np.int8)

    def _limit_and_apply(self, grid: np.ndarray, mask: np.ndarray, cell_type: Cell, limit: int):
        ys, xs = np.where(mask)
        if len(ys) == 0 or limit <= 0:
            return
        if len(ys) > limit:
            idx = self.rng.choice(len(ys), limit, replace=False)
            ys, xs = ys[idx], xs[idx]
        grid[ys, xs] = cell_type

    def _producer_crowding_penalty(self, local_count: int) -> float:
        if local_count >= 7:
            return 0.65
        if local_count >= 5:
            return 0.85
        return 1.00

    def spread_phase(self, t: int):
        f = self.fields
        old = self.bacteria
        new = old.copy()
        empty = (old == Cell.EMPTY) & (~self.inert_mask)
        chance_map = self.rng.random(old.shape)
        biofilm_bonus = np.where(f.biofilm == 1, 1.1, 1.0)

        counts = {cell: int(np.sum(old == cell)) for cell in self.traits}
        limits = {cell: max(0, self.traits[cell].spread_cap - counts[cell]) for cell in self.traits}

        cyano_algae_neighbors = convolve2d(
            np.isin(old, [Cell.CYANO, Cell.ALGAE]).astype(int),
            self.kernel,
            mode="same",
            boundary="wrap",
        )
        nitrifier_neighbors = convolve2d(
            np.isin(old, [Cell.NITROSO, Cell.NITOX]).astype(int),
            self.kernel,
            mode="same",
            boundary="wrap",
        )
        nitroso_q = convolve2d((old == Cell.NITROSO).astype(int), self.kernel, mode="same", boundary="wrap")
        local_density = convolve2d((old != Cell.EMPTY).astype(int), self.kernel, mode="same", boundary="wrap") / 8.0
        density_penalty = np.clip(1.0 - local_density, 0.05, 1.0)
        memory_penalty = np.clip(1.0 - f.memory, 0.1, 1.0)
        inhibitory_penalty = np.clip(1.0 - f.inhibitory / 0.01, 0.2, 1.0)
        phosphate_factor = np.clip(f.phosphate / 0.00008, 0.05, 1.25)

        def quorum(cell_type: Cell) -> np.ndarray:
            return convolve2d((old == cell_type).astype(int), self.kernel, mode="same", boundary="wrap")

        cy_q = quorum(Cell.CYANO)
        al_q = quorum(Cell.ALGAE)
        ht_q = quorum(Cell.HET)
        dn_q = quorum(Cell.DENO)

        cyano_quorum = np.clip(cy_q / 5.0, 0.0, 1.5)
        algae_quorum = np.clip(al_q / 5.0, 0.0, 1.5)
        het_quorum = np.clip(ht_q / 5.0, 0.0, 1.5)
        deno_quorum = np.clip(dn_q / 5.0, 0.0, 1.5)

        cy_same_penalty = np.clip(1.0 - cy_q / 8.0, 0.30, 1.0)
        cy_co2_factor = np.clip(f.co2 / 0.02, 0.10, 1.0)
        cy_o2_penalty = np.clip(1.0 - f.oxygen / 0.03, 0.20, 1.0)
        cy_n_factor = np.clip((f.ammonia + f.nitrate) / 0.008, 0.10, 1.15)
        cy_inhibitory_penalty = np.clip(1.0 - f.inhibitory / 0.015, 0.30, 1.0)

        cy_soft = np.sqrt(cy_same_penalty * cy_co2_factor * cy_o2_penalty)
        cyano_spread = (
            empty
            & (f.co2 > self.traits[Cell.CYANO].growth_threshold)
            & (f.phosphate > 0.000015)
            & (~self.soil_zone)
        )
        cy_mult = self.traits[Cell.CYANO].spread_chance
        cy_mult *= memory_penalty * f.light * np.minimum(f.oxygen * 30, 2.2) * biofilm_bonus
        cy_mult *= density_penalty * (1.0 - 0.28 * np.clip(cyano_quorum, 0.0, 1.0))
        cy_mult *= cy_soft * np.sqrt(cy_n_factor * cy_inhibitory_penalty) * inhibitory_penalty * phosphate_factor
        cyano_spread &= chance_map < cy_mult
        self._limit_and_apply(new, cyano_spread, Cell.CYANO, limits[Cell.CYANO])

        al_same_penalty = np.clip(1.0 - al_q / 8.0, 0.20, 1.0)
        al_co2_factor = np.clip(f.co2 / 0.02, 0.10, 1.0)
        al_o2_penalty = np.clip(1.0 - f.oxygen / 0.02, 0.10, 1.0)
        al_n_factor = np.clip((f.ammonia + f.nitrate) / 0.01, 0.10, 1.0)
        al_inhibitory_penalty = np.clip(1.0 - f.inhibitory / 0.01, 0.20, 1.0)

        al_soft = np.sqrt(al_same_penalty * al_co2_factor * al_o2_penalty)
        algae_spread = (
            empty
            & (f.co2 > self.traits[Cell.ALGAE].growth_threshold)
            & (f.light > 0.6)
            & (f.phosphate > 0.00002)
            & (~self.soil_zone)
        )
        al_mult = self.traits[Cell.ALGAE].spread_chance
        al_mult *= memory_penalty * f.light * np.minimum(f.oxygen * 20, 2.0) * biofilm_bonus
        al_mult *= density_penalty * (1.0 - 0.45 * np.clip(algae_quorum, 0.0, 1.0))
        al_mult *= al_soft * np.sqrt(al_n_factor * al_inhibitory_penalty) * inhibitory_penalty * phosphate_factor
        algae_spread &= chance_map < al_mult
        self._limit_and_apply(new, algae_spread, Cell.ALGAE, limits[Cell.ALGAE])

        het_spread = (
            empty
            & (f.labile > self.traits[Cell.HET].growth_threshold)
            & (f.phosphate > 0.00001)
            & (f.light < 0.7)
        )
        ht_mult = self.traits[Cell.HET].spread_chance * biofilm_bonus * memory_penalty * density_penalty * inhibitory_penalty
        ht_mult *= (1.0 + 0.3 * np.clip(het_quorum, 0.0, 1.0)) * phosphate_factor
        het_spread &= chance_map < ht_mult
        self._limit_and_apply(new, het_spread, Cell.HET, limits[Cell.HET])

        nitroso_spread = (
            empty
            & (f.ammonia > 0.0008)
            & (f.nitrite < 0.015)
            & (f.phosphate > 0.00001)
            & (f.oxygen > 0.002)
        )
        nts_mult = self.traits[Cell.NITROSO].spread_chance
        nts_mult *= np.minimum(f.oxygen * 65, 1.0)
        nts_mult *= biofilm_bonus * density_penalty * inhibitory_penalty * phosphate_factor
        nts_mult *= np.clip(1.0 - (nitroso_q / 10.0), 0.25, 1.0)
        nitroso_spread &= chance_map < nts_mult
        self._limit_and_apply(new, nitroso_spread, Cell.NITROSO, limits[Cell.NITROSO])

        nitox_spread = (
            empty
            & (f.nitrite > self.traits[Cell.NITOX].growth_threshold)
            & (f.oxygen < 0.02)
            & (f.phosphate > 0.00001)
        )
        ntx_mult = self.traits[Cell.NITOX].spread_chance * np.minimum(f.oxygen * 100, 1.0) * biofilm_bonus * density_penalty
        ntx_mult *= inhibitory_penalty * phosphate_factor
        nitox_spread &= chance_map < ntx_mult
        self._limit_and_apply(new, nitox_spread, Cell.NITOX, limits[Cell.NITOX])

        deno_drive = f.nitrate * f.refractory
        deno_spread = empty & (deno_drive > 5e-7) & (f.oxygen < 0.003) & (f.phosphate > 0.00001)
        dn_mult = self.traits[Cell.DENO].spread_chance * np.where(nitrifier_neighbors >= 2, 1.2, 1.0) * density_penalty
        dn_mult *= (1.0 + 0.4 * np.clip(deno_quorum, 0.0, 1.0))
        dn_mult *= np.where(f.refractory > 0.001, 1.2, 0.2)
        dn_mult *= np.where(self.depth_layer == 3, 1.4, 1.0)
        dn_mult *= inhibitory_penalty * phosphate_factor
        deno_spread &= chance_map < dn_mult
        self._limit_and_apply(new, deno_spread, Cell.DENO, limits[Cell.DENO])

        actino_spread = (
            empty
            & (f.refractory > 0.0022)
            & (f.labile < 0.46)
            & (f.phosphate > 0.00001)
        )
        at_mult = self.traits[Cell.ACTINO].spread_chance * density_penalty * inhibitory_penalty * phosphate_factor
        actino_spread &= chance_map < at_mult
        self._limit_and_apply(new, actino_spread, Cell.ACTINO, limits[Cell.ACTINO])

        alpha_drive = np.clip((f.ammonia * 200.0) + (f.nitrite * 100.0), 0.0, 1.5)
        alpha_spread = (
            empty
            & (f.labile > self.traits[Cell.ALPHA].growth_threshold)
            & (f.phosphate > 0.00001)
            & (~self.soil_zone)
        )
        alpha_spread &= chance_map < (
            self.traits[Cell.ALPHA].spread_chance * alpha_drive * density_penalty * inhibitory_penalty * phosphate_factor
        )
        self._limit_and_apply(new, alpha_spread, Cell.ALPHA, limits[Cell.ALPHA])

        ciliad_spread = (
            empty
            & (f.labile > self.traits[Cell.CILIAD].growth_threshold)
            & (f.phosphate > 0.00001)
            & (cyano_algae_neighbors >= 1)
        )
        ciliad_spread &= chance_map < (
            self.traits[Cell.CILIAD].spread_chance * density_penalty * inhibitory_penalty * phosphate_factor
        )
        self._limit_and_apply(new, ciliad_spread, Cell.CILIAD, limits[Cell.CILIAD])

        self.bacteria = new
        self.bacteria[self.inert_mask] = Cell.EMPTY

    def metabolism_phase(self):
        cfg = self.cfg
        f = self.fields
        new = self.bacteria.copy()

        prey_neighbors = convolve2d(
            np.isin(self.bacteria, [Cell.CYANO, Cell.ALGAE]).astype(int),
            self.kernel,
            mode="same",
            boundary="wrap",
        )
        cy_local_map = convolve2d((self.bacteria == Cell.CYANO).astype(int), self.kernel, mode="same", boundary="wrap")
        al_local_map = convolve2d((self.bacteria == Cell.ALGAE).astype(int), self.kernel, mode="same", boundary="wrap")

        for y in range(cfg.N):
            for x in range(cfg.N):
                if self.inert_mask[y, x]:
                    continue

                cell = Cell(int(self.bacteria[y, x]))
                if cell == Cell.EMPTY:
                    continue

                if cell in REACTIVATION_MAP:
                    f.dormant_steps[y, x] += 1
                    if f.dormant_steps[y, x] > cfg.max_dormant_steps:
                        new[y, x] = Cell.EMPTY
                    elif (
                        f.co2[y, x] > 0.0015
                        and f.oxygen[y, x] < 0.01
                        and f.light[y, x] > 0.20
                        and f.phosphate[y, x] > 0.00001
                        and f.dormant_steps[y, x] >= 2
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
                    ph = f.ph[y, x]
                    o2 = f.oxygen[y, x]
                    co2 = f.co2[y, x]

                    stress_count = 0
                    stress_count += int(ph < 6.2 or ph > 8.1)
                    stress_count += int(o2 > 0.02)
                    stress_count += int(co2 < 0.0010)
                    stress_count += int(f.inhibitory[y, x] > 0.015)
                    stress_count += int(f.phosphate[y, x] < 0.000012)
                    cy_stress = stress_count >= 3

                    if cy_stress:
                        f.dormant_steps[y, x] += 1
                        f.inhibitory[y, x] += 0.0005
                        f.phosphate[y, x] += 0.00001
                        if f.dormant_steps[y, x] > 10:
                            new[y, x] = Cell.DORMANT_CYANO
                            f.dormant_steps[y, x] = 0
                    else:
                        f.dormant_steps[y, x] = max(0, f.dormant_steps[y, x] - 1)
                        if f.co2[y, x] > cfg.photo_rate * f.light[y, x] and threshold < f.co2[y, x]:
                            if (
                                f.phosphate[y, x] > 0.00002
                                and (f.ammonia[y, x] > 0.00006 or f.nitrate[y, x] > 0.00012)
                            ):
                                crowd_penalty = self._producer_crowding_penalty(int(cy_local_map[y, x]))
                                f.co2[y, x] -= cfg.photo_rate * f.light[y, x] * crowd_penalty
                                f.labile[y, x] += cfg.sugar_yield_cyano * f.light[y, x] * crowd_penalty
                                f.oxygen[y, x] += 0.05 * f.light[y, x] * crowd_penalty
                                f.phosphate[y, x] = max(0.0, f.phosphate[y, x] - 0.000015)
                                f.inhibitory[y, x] += 0.0002
                            elif (
                                f.light[y, x] < 0.25
                                and f.labile[y, x] > 0.0006
                                and f.oxygen[y, x] > 0.0004
                            ):
                                f.labile[y, x] -= 0.0003
                                f.oxygen[y, x] -= 0.0001
                                f.co2[y, x] += 0.00015
                    if f.co2[y, x] < traits.survival_threshold and self.rng.random() < 0.15:
                        new[y, x] = Cell.EMPTY

                elif cell == Cell.ALGAE:
                    alg_stress = (
                        (f.oxygen[y, x] > cfg.dormant_oxygen_trigger and f.light[y, x] > 0.65)
                        or (f.co2[y, x] < 0.0015)
                        or (f.inhibitory[y, x] > 0.01)
                        or (f.phosphate[y, x] < 0.00002)
                    )
                    if alg_stress:
                        f.dormant_steps[y, x] += 1
                        f.phosphate[y, x] += 0.00001
                        if f.dormant_steps[y, x] > 5:
                            new[y, x] = Cell.DORMANT_ALGAE
                            f.dormant_steps[y, x] = 0
                    else:
                        f.dormant_steps[y, x] = max(0, f.dormant_steps[y, x] - 1)
                        if f.co2[y, x] > cfg.photo_rate * f.light[y, x] and threshold < f.co2[y, x]:
                            if (
                                f.phosphate[y, x] > 0.00003
                                and (f.ammonia[y, x] > 0.0001 or f.nitrate[y, x] > 0.0002)
                            ):
                                boost = min(f.ammonia[y, x] * 20, 1.1)
                                crowd_penalty = self._producer_crowding_penalty(int(al_local_map[y, x]))
                                f.co2[y, x] -= cfg.photo_rate * f.light[y, x] * crowd_penalty
                                f.labile[y, x] += cfg.sugar_yield_algae * f.light[y, x] * boost * crowd_penalty
                                f.oxygen[y, x] += 0.05 * f.light[y, x] * crowd_penalty
                                f.phosphate[y, x] = max(0.0, f.phosphate[y, x] - 0.00002)
                                f.inhibitory[y, x] += 0.0003
                    if f.co2[y, x] < traits.survival_threshold:
                        new[y, x] = Cell.EMPTY

                elif cell == Cell.HET:
                    if f.labile[y, x] < 0.001 and self.rng.random() < 0.5:
                        new[y, x] = Cell.EMPTY
                    elif (
                        f.labile[y, x] > cfg.respiration_rate
                        and f.oxygen[y, x] > traits.survival_threshold
                        and f.phosphate[y, x] > 0.00001
                        and threshold < f.labile[y, x]
                    ):
                        f.labile[y, x] -= cfg.respiration_rate
                        f.oxygen[y, x] -= 0.006
                        f.co2[y, x] += 0.0005
                        f.ammonia[y, x] += cfg.ammonia_release
                        f.phosphate[y, x] += 0.00003
                        f.inhibitory[y, x] += 0.0008
                    elif (
                        f.labile[y, x] > 0.002
                        and f.oxygen[y, x] <= traits.survival_threshold
                        and f.nitrate[y, x] > 0.0002
                        and f.phosphate[y, x] > 0.00001
                    ):
                        f.labile[y, x] -= 0.002
                        f.nitrate[y, x] -= 0.0002
                        f.co2[y, x] += 0.0003
                        f.ammonia[y, x] += 0.001
                        f.phosphate[y, x] += 0.00003
                        f.inhibitory[y, x] += 0.0008

                elif cell == Cell.NITROSO:
                    if f.phosphate[y, x] < 0.00001:
                        new[y, x] = Cell.EMPTY
                    elif f.ammonia[y, x] > cfg.oxidation_rate and f.oxygen[y, x] > 0.00003 and threshold < f.ammonia[y, x]:
                        f.ammonia[y, x] -= cfg.oxidation_rate
                        f.oxygen[y, x] -= 0.0015
                        f.nitrite[y, x] += 0.006
                        f.nitrate[y, x] += 0.001
                        f.phosphate[y, x] = max(0.0, f.phosphate[y, x] - 0.000005)
                    if f.ammonia[y, x] < 0.00018 and self.rng.random() < 0.15:
                        new[y, x] = Cell.EMPTY

                elif cell == Cell.NITOX:
                    if f.phosphate[y, x] < 0.00001:
                        new[y, x] = Cell.EMPTY
                    elif f.nitrite[y, x] > traits.growth_threshold and f.oxygen[y, x] > 0.00002 and threshold < f.nitrite[y, x]:
                        f.nitrite[y, x] -= 0.0040
                        f.oxygen[y, x] -= 0.0015
                        f.nitrate[y, x] += 0.0070
                        f.phosphate[y, x] = max(0.0, f.phosphate[y, x] - 0.000005)
                    if f.nitrite[y, x] < traits.survival_threshold:
                        new[y, x] = Cell.EMPTY

                elif cell == Cell.DENO:
                    if f.oxygen[y, x] > 0.002:
                        f.dormant_steps[y, x] += 1
                        if f.dormant_steps[y, x] > 5:
                            new[y, x] = Cell.DORMANT_DENO
                            f.dormant_steps[y, x] = 0
                    else:
                        f.dormant_steps[y, x] = max(0, f.dormant_steps[y, x] - 1)
                        deno_drive = f.nitrate[y, x] * f.refractory[y, x]
                        enough_drive = deno_drive > 5e-7
                        if (
                            enough_drive
                            and f.phosphate[y, x] > 0.00001
                            and threshold < deno_drive * 1000
                        ):
                            consumption = 0.0002 if self.depth_layer[y, x] == 3 else 0.00035
                            carbon_use = 0.0011 if self.depth_layer[y, x] == 3 else 0.0013

                            if f.oxygen[y, x] < 0.005:
                                consumption *= 1.08
                                carbon_use *= 1.08

                            f.nitrate[y, x] = max(0.0, f.nitrate[y, x] - consumption)
                            f.refractory[y, x] = max(0.0, f.refractory[y, x] - carbon_use)
                            f.co2[y, x] += 0.0012
                            f.oxygen[y, x] += 0.0002
                            f.phosphate[y, x] += 0.000015
                            f.inhibitory[y, x] += 0.0003
                        elif self.rng.random() < 0.3:
                            new[y, x] = Cell.EMPTY

                elif cell == Cell.ACTINO:
                    if f.refractory[y, x] < 0.0010 and self.rng.random() < 0.12:
                        new[y, x] = Cell.EMPTY
                    elif f.phosphate[y, x] > 0.00001 and threshold < f.refractory[y, x]:
                        use = min(0.00225, f.refractory[y, x])
                        decay = use * (1.0 - min(0.6, f.refractory[y, x] * 0.2))
                        f.refractory[y, x] -= decay
                        f.labile[y, x] += decay * 0.45
                        f.phosphate[y, x] += 0.00002
                        f.inhibitory[y, x] += 0.05 * decay

                elif cell == Cell.ALPHA:
                    local_drive = f.ammonia[y, x] + f.nitrite[y, x]
                    if local_drive < 0.0005 or f.labile[y, x] < traits.survival_threshold or f.phosphate[y, x] < 0.00001:
                        new[y, x] = Cell.EMPTY

                elif cell == Cell.CILIAD:
                    if f.ph[y, x] < 6.4 or f.oxygen[y, x] < 0.00003 or f.phosphate[y, x] < 0.00001:
                        new[y, x] = Cell.EMPTY
                    elif prey_neighbors[y, x] >= 2 and self.rng.random() < 0.03:
                        prey_region = np.zeros((cfg.N, cfg.N), dtype=bool)
                        y0, y1 = max(0, y - 1), min(cfg.N, y + 2)
                        x0, x1 = max(0, x - 1), min(cfg.N, x + 2)
                        prey_region[y0:y1, x0:x1] = np.isin(
                            self.bacteria[y0:y1, x0:x1], [Cell.CYANO, Cell.ALGAE]
                        )
                        py, px = np.where(prey_region)
                        if len(py) > 0:
                            idx = self.rng.integers(len(py))
                            new[py[idx], px[idx]] = Cell.EMPTY
                            f.labile[y, x] += 0.003
                            f.refractory[y, x] += 0.004
                            f.ammonia[y, x] += 0.00005
                            f.nitrate[y, x] += 0.0005
                            f.phosphate[y, x] += 0.00004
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
            if name == "ph":
                delta *= 0.2
            delta_maps[name] = delta
            total_delta += delta

        noise_floor = np.mean([np.std(delta_maps[name]) for name in FIELD_NAMES])
        threshold = max(cfg.detection_floor, noise_floor)
        f.detection_threshold = np.full((cfg.N, cfg.N), threshold)
        f.detection_threshold *= 1 + cfg.hardening_gain * np.clip(f.memory, 0, 2)

        detectable = total_delta > f.detection_threshold
        collapse_mask = total_delta > (
            cfg.collapse_gain * np.maximum(f.detection_threshold, cfg.equilibrium_epsilon)
        )
        resolved = total_delta * detectable * (~collapse_mask)

        env_gradient = (
            np.abs(f.light - np.roll(f.light, 1, axis=0))
            + np.abs(f.oxygen - np.roll(f.oxygen, 1, axis=1))
            + np.abs(f.labile - np.roll(f.labile, 1, axis=0))
            + np.abs(f.refractory - np.roll(f.refractory, 1, axis=1))
            + np.abs(f.inhibitory - np.roll(f.inhibitory, 1, axis=0))
            + np.abs(f.ammonia - np.roll(f.ammonia, 1, axis=1))
            + np.abs(f.phosphate - np.roll(f.phosphate, 1, axis=0))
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
            f"CO2={f.co2.mean():.4f}, LAB={f.labile.mean():.4f}, REF={f.refractory.mean():.4f}, INH={f.inhibitory.mean():.4f}, "
            f"NH3={f.ammonia.mean():.4f}, NO2-={f.nitrite.mean():.4f}, NO3-={f.nitrate.mean():.4f}, PO4={f.phosphate.mean():.4f}, "
            f"O2={f.oxygen.mean():.4f}, pH={f.ph.mean():.2f}, "
            f"Hz_mean={np.mean(f.hz_local):.4f}, TE_eq={self.metrics.te_equilibrium_global[-1]:.4f}, Collapse={np.mean(f.collapse_mask):.4f}"
        )
        self.metrics.log_messages.append(msg)
        print(msg)

        for label, cell in [
            ("CYANO", Cell.CYANO),
            ("ALGAE", Cell.ALGAE),
            ("HET", Cell.HET),
            ("NITROSO", Cell.NITROSO),
            ("NITOX", Cell.NITOX),
            ("DENO", Cell.DENO),
            ("ACTINO", Cell.ACTINO),
            ("ALPHA", Cell.ALPHA),
            ("CILIAD", Cell.CILIAD),
        ]:
            self.metrics.graph_data[label].append(int(np.sum(self.bacteria == cell)))
        self.metrics.graph_data["Steps"].append(t)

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

    def save_logs(self, path: str = "simulation_logs.txt"):
        with open(path, "w", encoding="utf-8") as f:
            for msg in self.metrics.log_messages:
                f.write(msg + "\n")

    def plot_population_dynamics(self, path: str = "population_dynamics.png"):
        plt.figure(figsize=(10, 6))
        for microbe in [
            "CYANO",
            "ALGAE",
            "HET",
            "NITROSO",
            "NITOX",
            "DENO",
            "ACTINO",
            "ALPHA",
            "CILIAD",
        ]:
            plt.plot(
                self.metrics.graph_data["Steps"],
                self.metrics.graph_data[microbe],
                label=microbe,
                marker="o",
            )
        plt.xlabel("Timestep")
        plt.ylabel("Population")
        plt.title("Microbe Population Dynamics Over Time")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(path)
        plt.show()

    def plot_te_metrics(self):
        steps = list(range(len(self.metrics.te_equilibrium_global)))
        plt.figure(figsize=(10, 5))
        plt.plot(steps, self.metrics.te_equilibrium_global, label="TE equilibrium")
        plt.plot(steps, self.metrics.hz_mean_global, label="Mean local Hz")
        plt.plot(steps, self.metrics.collapse_fraction_global, label="Collapse fraction")
        plt.xlabel("Timestep")
        plt.ylabel("Metric value")
        plt.title("TE / Resolution Diagnostics")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    sim = MicrobialBloomSim(SimConfig()).run()
    sim.save_logs()
    sim.plot_population_dynamics()
    sim.plot_te_metrics()