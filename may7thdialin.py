import numpy as np
from scipy.signal import convolve2d
import matplotlib.pyplot as plt

# Grid and time
N = 125
timesteps = 6000
graph_steps = list(range(0, 6000, 500))
spatial_plot_steps = [500, 1500, 3000, 4500, 5999]
dt = 0.01

# Cell states
EMPTY, CYANO, HET, NITROSO, DENO, DORMANT_CYANO, NITOX, DORMANT_DENO, ALGAE, DORMANT_ALGAE, ACTINO, ALPHA, CILIAD = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12

# Initialize bacteria grid
bacteria = np.zeros((N, N), dtype=int)

# Define inert patches (10% of grid, ~1563 cells)
np.random.seed(42)
inert_mask = np.zeros((N, N), dtype=bool)
num_inert_cells = int(0.1 * N * N)
inert_indices = np.random.choice(N * N, num_inert_cells, replace=False)
inert_mask.flat[inert_indices] = True

# Define soil zone (rows 115–124)
soil_zone = np.zeros((N, N), dtype=bool)
soil_zone[115:125, :] = True
inert_mask[soil_zone] = True

# Define depth layers (0–3)
depth_layer = np.zeros((N, N), dtype=int)
depth_layer[0:42, :] = 0
depth_layer[42:84, :] = 1
depth_layer[84:115, :] = 2
depth_layer[115:125, :] = 3

# Initialize bacteria in non-inert areas
bacteria[57:62, 57:62] = CYANO
bacteria[85:90, 85:90] = ALGAE
bacteria[12:17, 12:17] = HET
bacteria[25:30, 25:30] = HET
bacteria[115:120, 2:5] = HET
bacteria[115:120, 120:125] = HET
bacteria[24, 24] = NITROSO
bacteria[37, 37] = DENO
bacteria[100, 25] = DENO
bacteria[18, 100] = DENO
bacteria[26, 26] = NITOX
bacteria[105, 105] = ALPHA
bacteria[7:12, 7:12] = CILIAD

# Set bacteria in inert areas to EMPTY
bacteria[inert_mask] = EMPTY

# Verify NITROSO and NITOX initial positions
if inert_mask[24, 24]:
    print("Warning: NITROSO initial position [24, 24] is an inert cell. Adjusting position.")
    bacteria[23, 23] = NITROSO
    bacteria[24, 24] = EMPTY
if inert_mask[26, 26]:
    print("Warning: NITOX initial position [26, 26] is an inert cell. Adjusting position.")
    bacteria[25, 25] = NITOX
    bacteria[26, 26] = EMPTY

# Environment
light = np.ones((N, N))
co2 = np.full((N, N), 0.05)
organic = np.zeros((N, N))
dom_refractory = np.zeros((N, N))
oxygen = np.zeros((N, N))
oxygen[30:42, 30:42] = 0.00006
oxygen[93:105, 18:30] = 0.00006
oxygen[12:24, 93:105] = 0.00006
ammonia = np.zeros((N, N))
ammonia[24:28, 24:28] = 0.003
nitrite = np.zeros((N, N))
nitrate = np.zeros((N, N))
nitrate[37:41, 37:41] = 0.0012
nitrate[100:104, 25:29] = 0.0008
nitrate[18:22, 100:104] = 0.0006
ph = np.full((N, N), 7.0)
dormant_steps = np.zeros((N, N), dtype=int)
high_substrate_steps = np.zeros((N, N), dtype=int)
biofilm = np.zeros((N, N), dtype=int)
memory = np.zeros((N, N))
low_oxygen_steps = np.zeros((N, N), dtype=int)

# Micronutrient field
micronutrient = np.full((N, N), 0.00001)
micronutrient[24:28, 24:28] = 0.0002
micronutrient[37:41, 37:41] = 0.0002
micronutrient[100:104, 25:29] = 0.0002
micronutrient[18:22, 100:104] = 0.0002
D_micronutrient = 0.01

# Siderophore field
siderophore = np.zeros((N, N))

# Metal memory field
metal_memory = np.zeros((N, N))
metal_memory_threshold = 0.0001

# Micronutrient thresholds
required_threshold = {
    HET: 0.000002,
    NITROSO: 0.000003,
    NITOX: 0.000004,
    DENO: 0.000004,
}
scaling_factor = 2000

# Boost initial CO₂
co2[57:62, 57:62] += 0.02
co2[85:90, 85:90] += 0.02

# TFT harmonic pulses setup
fibonacci = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233]
f_n = np.array(fibonacci) / np.sum(fibonacci)
A_0 = 0.5
T = 200

# Define harmonic pulse function
def harmonic_pulse(t):
    pulse = np.zeros((N, N))
    for f in f_n:
        pulse += A_0 * np.sin(2 * np.pi * f * t / T)
    return pulse / len(f_n)

# ContrastIndex tracking
contrast_cyano = []
contrast_algae = []
contrast_het = []
contrast_nitroso = []
contrast_nitox = []
contrast_deno = []
contrast_actino = []
contrast_alpha = []
contrast_ciliad = []
contrast_organic = []
contrast_ammonia = []
contrast_nitrite = []
contrast_nitrate = []
contrast_oxygen = []
contrast_co2 = []

# Lists to store population data for graphing
graph_data = {
    'CYANO': [],
    'ALGAE': [],
    'HET': [],
    'NITROSO': [],
    'NITOX': [],
    'DENO': [],
    'ACTINO': [],
    'ALPHA': [],
    'CILIAD': [],
    'Steps': []
}

# Dictionary to store bacteria grids for spatial plotting
spatial_data = {step: [] for step in spatial_plot_steps}

# List to store log messages
log_messages = []

# Parameters (with updated adjustments)
photo_rate = 0.003
sugar_yield_cyano = 0.3
sugar_yield_algae = 0.4
dom_lability_cyano = 0.9
dom_lability_algae = 0.4
respiration_rate = 0.005
ammonia_release = 0.02
oxidation_rate = 0.001
growth_threshold_cyano = 0.0018
growth_threshold_algae = 0.002
growth_threshold_het = 0.005
growth_threshold_nitroso = 0.0005
growth_threshold_nitox = 0.0002
growth_threshold_deno = 0.0002
growth_threshold_actino = 0.0003
growth_threshold_alpha = 0.0003
spread_chance_cyano = 0.050  
spread_chance_algae = 0.130  
spread_chance = 0.002
spread_chance_deno = 0.009
spread_chance_het = 0.002
spread_chance_actino = 0.00005
spread_chance_alpha = 0.00005
spread_chance_ciliad = 0.00002
b_cyano = 0.05
b_algae = 0.05
b_het = 0.3
b_nitroso = 0.05
b_nitox = 0.05
b_deno = 0.20
b_actino = 0.05
b_alpha = 0.05
k_contrast = 2.0
survival_threshold_cyano = 0.001
survival_threshold_algae = 0.001
survival_threshold_het = 0.0002
survival_threshold_nitroso = 0.0002
survival_threshold_nitox = 0.0002
survival_threshold_deno = 0.0003
survival_threshold_actino = 0.0002
survival_threshold_alpha = 0.0002
D_co2 = 0.05
D_organic = 0.02
D_ammonia = 0.008
D_oxygen = 0.02
D_nitrite = 0.01
D_nitrate = 0.001
D_ph = 0.0005
decay_organic = 0.0015
decay_ammonia = 0.000005
decay_oxygen = 0.00001
decay_nitrite = 0.000005
decay_nitrate = 0.000001
co2_replenish = 0.007
oxygen_trickle = 0.00002
het_threshold = 0.002
nitroso_threshold = 0.001
nitox_threshold = 0.001
deno_threshold = 0.001
organic_carrying_capacity = 0.001
ammonia_carrying_capacity = 0.0005
nitrite_carrying_capacity = 0.0005
nitrate_carrying_capacity = 0.002
max_dormant_steps = 50
max_high_substrate_steps = 20
efficiency_cap = 0.7
nutrient_sink = 0.000005
contrast_threshold = 0.005
dormancy_oxygen_threshold = 0.0001
reactivation_oxygen_threshold = 0.001

# Seed organic patches
organic[12:16, 12:16] = 0.030
organic[55:59, 55:59] = 0.030
organic[87:91, 87:91] = 0.030

# Kernel for neighbor counting
kernel = np.ones((3, 3))
kernel[1, 1] = 0

# Protection regions
cyano_protection = np.zeros((N, N), dtype=bool)
algae_protection = np.zeros((N, N), dtype=bool)
cyano_protection[52:67, 52:67] = True
algae_protection[80:95, 80:95] = True

# Protection zones
het_actino_safe_zone = np.zeros((N, N), dtype=bool)
het_actino_safe_zone[20:25, 20:25] = True
het_actino_safe_zone[100:105, 100:105] = True
alpha_safe_zone = np.zeros((N, N), dtype=bool)
alpha_safe_zone[60:65, 60:65] = True

# Laplacian for diffusion
def laplacian(field):
    return (
        -4 * field +
        np.roll(field, 1, axis=0) + np.roll(field, -1, axis=0) +
        np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1)
    )

# Substrate injection
def inject_substrates(t):
    pulse = harmonic_pulse(t)
    organic[10:15, 10:15] += 0.005 + pulse[10:15, 10:15] * 0.0005
    ammonia[22:27, 22:27] += 0.001 + pulse[22:27, 22:27] * 0.0002
    organic[100:105, 100:105] += 0.040 + pulse[100:105, 100:105] * 0.0005  # Reduced from 0.045
    organic[75:80, 25:30] += 0.005 + pulse[75:80, 25:30] * 0.0005
    ammonia[50:55, 50:55] += 0.002 + pulse[50:55, 50:55] * 0.0002
    if len(contrast_oxygen) >= 10 and np.mean(contrast_oxygen[-10:]) < 0.002 and ph.mean() < 7.2:
        oxygen[57:62, 57:62] += harmonic_pulse(t)[57:62, 57:62] * 0.001

# TFT Logic Function
def apply_tft_logic(t, bacteria, organic, organic_prod, ammonia, ammonia_prod, co2, light, dom_refractory, ph, contrast_cyano, contrast_oxygen, contrast_nitrate, siderophore, harmonic_pulse, kernel):
    new_bacteria = bacteria.copy()
    gradient_field = np.gradient(harmonic_pulse(t))
    gradient_intensity = np.sqrt(gradient_field[0]**2 + gradient_field[1]**2)
    cyano_stress = gradient_intensity > 0.4
    cyano_density = convolve2d((bacteria == CYANO).astype(int), kernel, mode='same', boundary='wrap')
    cyano_density_stress = cyano_density > 5
    if np.any(cyano_stress & cyano_density_stress):
        death_chance = np.random.rand(N, N)
        new_bacteria[(bacteria == CYANO) & (death_chance < 0.4) & cyano_stress & cyano_density_stress] = EMPTY

    organic_leakage_mask = (light > 0.9) & (co2 > 0.08)
    organic[organic_leakage_mask] += 0.0005
    organic_prod += np.sum(organic_leakage_mask) * 0.0005

    ammonia_pulse = 0.0008 + 0.0002 * harmonic_pulse(t)
    ammonia_pulse_mask = (bacteria == CYANO) & (light > 0.6) & (co2 > 0.05)
    ammonia[ammonia_pulse_mask] += ammonia_pulse[ammonia_pulse_mask]
    ammonia_prod += np.sum(ammonia_pulse[ammonia_pulse_mask])

    if len(contrast_cyano) >= 10:
        decay_rate = np.mean(np.diff(contrast_cyano[-10:]))
        if decay_rate < 0:
            organic += dom_refractory * 0.1

    pH_phase = harmonic_pulse(t) * (light > 0.6) * (organic > 0.0001)
    ph += 0.01 * pH_phase * np.exp(-np.abs(ph - 7.0))

    if t % 100 == 0 and len(contrast_oxygen) > 0 and len(contrast_nitrate) > 0:
        Λ_micro = harmonic_pulse(t)
        siderophore += Λ_micro * (
            (contrast_oxygen[-1] < 0.002) * 0.0001 +
            (contrast_nitrate[-1] < 0.0001) * 0.00005
        )

    return new_bacteria, organic, organic_prod, ammonia, ammonia_prod, ph, siderophore

# Main simulation loop
try:
    for t in range(timesteps):
        # Initialize counters
        cyano_growth = 0
        cyano_death = 0
        algae_growth = 0
        algae_death = 0
        het_growth = 0
        het_death = 0
        nitroso_growth = 0
        nitroso_death = 0
        nitox_growth = 0
        nitox_death = 0
        deno = 0
        deno_death = 0
        actino_growth = 0
        actino_death = 0
        alpha_growth = 0
        alpha_death = 0
        ciliad_growth = 0
        ciliad_death = 0
        organic_prod = 0
        organic_cons = 0
        ammonia_prod = 0
        ammonia_cons = 0
        nitrite_prod = 0
        nitrite_cons = 0
        nitrate_prod = 0
        nitrate_cons = 0
        oxygen_prod = 0
        oxygen_cons = 0
        co2_prod = 0
        co2_cons = 0
        total_deaths = np.zeros((N, N), dtype=int)

        # Compute population counts
        cyano_count = np.sum(bacteria == CYANO)
        algae_count = np.sum(bacteria == ALGAE)
        het_count = np.sum(bacteria == HET)
        nitroso_count = np.sum(bacteria == NITROSO)
        nitox_count = np.sum(bacteria == NITOX)
        deno_count = np.sum(bacteria == DENO)
        actino_count = np.sum(bacteria == ACTINO)
        alpha_count = np.sum(bacteria == ALPHA)
        ciliad_count = np.sum(bacteria == CILIAD)

        # Harmonic light modulation
        light = 0.5 + 0.3 * np.sin(0.4 * np.arange(N)[:, None] + 0.04 * t + 4.0) * np.cos(0.4 * np.arange(N)[None, :] + 0.04 * t + 4.0)
        depth_gradient = 0.5 + 0.5 / (1 + np.exp((np.arange(N) - 62.5) / 12.5))
        light *= depth_gradient[:, None]
        light *= 0.75 + 0.25 * np.cos(np.linspace(0, 2 * np.pi, N))[None, :]
        light += harmonic_pulse(t) * 0.1

        # Apply depth-based light reduction
        light[depth_layer == 1] *= 0.5
        light[depth_layer == 2] *= 0.3
        light[depth_layer == 3] = 0.02

        # Destructive interference
        if t % 1600 == 0:
            light[50:75, 50:75] *= 0.5

        light = np.clip(light, 0, 1.2)

        # Apply depth-driven gradients
        oxygen[soil_zone] *= 0.1
        organic[soil_zone] += 0.001

        # Bloom phase logic
        bloom_phase = "growth" if t < 1600 else "peak" if t <= 2800 else "decline"
        organic_injection_factor = 1.5 if bloom_phase == "growth" else 0.7 if bloom_phase == "decline" else 1.0
        ammonia_injection_factor = 1.5 if bloom_phase == "growth" else 0.7 if bloom_phase == "decline" else 1.0

        # Disruptions
        decay_organic_mod = decay_organic
        nitroso_nitrate_boost = 0.015
        co2_replenish_mod = co2_replenish
        if t == 2400:
            pulse = harmonic_pulse(t)
            ammonia[50:75, 50:75] += (0.005 + pulse[50:75, 50:75] * 0.002) * ammonia_injection_factor
        if t == 2480:
            mask = (bacteria == HET) & (ammonia > 0.080)
            death_chance = np.random.rand(N, N)
            bacteria[mask & (death_chance < 0.5)] = EMPTY
            decay_organic_mod = decay_organic * 0.8
        if 2480 <= t < 2560:
            decay_organic_mod = decay_organic * 0.8
        if t == 2560:
            nitroso_nitrate_boost = 0.01
        if t == 2640:
            ph[50:75, 50:75] -= 0.3
            co2_replenish_mod = co2_replenish + harmonic_pulse(t).mean() * 0.0005
        if t == 1600:
            organic += 0.005

        # Tier 2 oscillatory contradiction injection
        if 1440 <= t < 1480:
            pulse = harmonic_pulse(t)
            oxygen[67:82, 67:82] += 0.05 * pulse[67:82, 67:82]
        if 1520 <= t < 1560:
            pulse = harmonic_pulse(t)
            nitrate[25:37, 25:37] += 0.005 * pulse[25:37, 25:37]

        # Periodic oxygen collapse
        if t % 1000 == 0:
            oxygen *= 0.5

        # Abiotic oxygen rescue loop
        if t % 1000 == 500:
            oxygen[50:75, 50:75] += 0.002

        # Periodic NO₃ spike for DENO
        if t == 1600 and nitrate.mean() < 0.0005:
            nitrate[37:41, 37:41] += 0.004
            nitrate[95:99, 20:24] += 0.004
            nitrate[15:19, 95:99] += 0.004
        elif t % 2000 == 0:
            nitrate[37:41, 37:41] += 0.003

        # CO₂ boost for CYANO and ALGAE
        if t % 1000 == 0:
            co2[57:62, 57:62] += 0.01
            co2[85:90, 85:90] += 0.015

        # Field-level oscillators
        if t % 600 == 0:
            nitrate[25:29, 25:29] *= 0.5
            oxygen[93:97, 93:97] *= 0.5

        # Memory clearing
        if t % 2000 == 0:
            memory[50:55, 50:55] = 0
            memory[75:80, 75:80] = 0

        # Periodic organic niches for HET with seeding
        if t % 200 == 0:
            organic[20:25, 20:25] += 0.040 * 1.5  # Reduced from 0.045
            organic[100:105, 100:105] += 0.040 * 1.5
            organic[soil_zone] += 0.015
        if t in [500, 1000, 2000, 3000]:
            bacteria[115:120, 0:5] = HET
            bacteria[115:120, 120:125] = HET
        if t in [500, 1000]:
            bacteria[20:25, 20:25] = HET
            bacteria[100:105, 100:105] = HET
        if t == 1000:
            bacteria[115:116, 0:5] = ACTINO

        # ALPHA burst
        if t % 800 == 0 and t > 0 and np.mean(ammonia) > 0.0008:
            bacteria[60:65, 60:65] = ALPHA

        # Micronutrient dynamics
        micronutrient += dt * (D_micronutrient * laplacian(micronutrient) - nutrient_sink)
        micronutrient += ammonia * 0.001
        if len(contrast_oxygen) > 0 and contrast_oxygen[-1] < 0.002:
            micronutrient += harmonic_pulse(t) * 0.0001

        # Siderophore dynamics
        micronutrient += dt * (D_micronutrient * laplacian(siderophore))
        siderophore = np.clip(siderophore, 0, 0.001)
        micronutrient = np.clip(micronutrient, 0, 0.001)

        # Semi-refractory organic pool
        dom_refractory = np.clip(organic * 0.5, 0, 1.0)
        organic -= dom_refractory * 0.15

        # Organic leakage
        organic[~soil_zone] += 0.0005

        # Spatial nitrate pockets
        if 400 <= t < 800:
            nitrate[25:50, 25:50] += 0.001
            oxygen[25:50, 25:50] *= 0.2

        # Diffusion
        organic_stress = np.mean(contrast_organic[-10:]) if len(contrast_organic) >= 10 else 0
        ammonia_stress = np.mean(contrast_ammonia[-10:]) if len(contrast_ammonia) >= 10 else 0
        nitrite_stress = np.mean(contrast_nitrite[-10:]) if len(contrast_nitrite) >= 10 else 0
        nitrate_stress = np.mean(contrast_nitrate[-10:]) if len(contrast_nitrate) >= 10 else 0
        oxygen_stress = np.mean(contrast_oxygen[-10:]) if len(contrast_oxygen) >= 10 else 0

        organic_decay_factor = decay_organic_mod * (1 + 2 * max(0, organic_stress - contrast_threshold))
        ammonia_decay_factor = decay_ammonia * (1 + 2 * max(0, ammonia_stress - contrast_threshold))
        nitrite_decay_factor = decay_nitrite * (1 + 2 * max(0, nitrite_stress - contrast_threshold))
        nitrate_decay_factor = decay_nitrate * (1 + 2 * max(0, nitrate_stress - contrast_threshold))
        oxygen_decay_factor = decay_oxygen * (1 + 2 * max(0, oxygen_stress - contrast_threshold))

        D_oxygen_eff = D_oxygen * (1 - 0.2 * biofilm)
        if t < 1600:
            D_nitrate_eff = D_nitrate * 5
        else:
            D_nitrate_eff = D_nitrate

        carbon_sink = np.maximum(0, co2 - 0.1) * 0.01
        co2 -= carbon_sink

        co2 += dt * (D_co2 * laplacian(co2) + co2_replenish_mod - nutrient_sink)
        organic += dt * (D_organic * (1 - 0.2 * biofilm) * laplacian(organic) - organic_decay_factor * organic - nutrient_sink)
        ammonia += dt * (D_ammonia * (1 - 0.2 * biofilm) * laplacian(ammonia) - ammonia_decay_factor * ammonia - nutrient_sink)
        nitrite += dt * (D_nitrite * (1 - 0.2 * biofilm) * laplacian(nitrite) - nitrite_decay_factor * nitrite - nutrient_sink)
        nitrate += dt * (D_nitrate_eff * laplacian(nitrate) - nitrate_decay_factor * nitrate - nutrient_sink)
        if t < 2000:
            nitrate = np.clip(nitrate, 0, 0.005)
        else:
            nitrate = np.clip(nitrate, 0, 0.002)

        if t < 800:
            oxygen += 0.00005
        oxygen += dt * (D_oxygen_eff * laplacian(oxygen) - oxygen_decay_factor * oxygen + oxygen_trickle - nutrient_sink)
        oxygen = np.clip(oxygen, 0, 0.05)

        # pH dynamics
        ph += dt * (
            D_ph * laplacian(ph)
            + 0.05 * (co2 - 0.05)
            - 0.1 * ammonia
            + 0.15 * nitrate
            - 0.025 * (ph - 7.0)
            + 0.2 * np.sin(t / 200.0)
            + 0.05 * np.sin(t / 50.0) * (nitrate > 0.002)
        )
        if bloom_phase == "decline":
            ph -= 0.1
        ph = np.clip(ph, 6.5, 7.5)
        co2 = np.clip(co2, 0, None)
        organic = np.clip(organic, 0, 5)
        ammonia = np.clip(ammonia, 0, 5)
        nitrite = np.clip(nitrite, 0, 5)

        # Nutrient flux from soil
        ammonia[soil_zone] += 0.000002
        nitrite[soil_zone] += 0.00005
        nitrate[soil_zone] += 0.0001

        # Contrast-aware feedback
        if len(contrast_organic) > 0 and len(contrast_oxygen) > 0:
            if contrast_organic[-1] > 0.003 and contrast_oxygen[-1] < 0.002:
                co2_replenish_mod *= 0.5
                decay_organic_mod *= 0.5

        # Oxygen fluctuations
        if t % 60 == 0:
            oxygen[37:41, 37:41] *= 0.9
            oxygen[75:79, 75:79] *= 0.9
        if t % 100 == 0:
            oxygen[37:41, 37:41] *= 0.7
            oxygen[75:79, 75:79] *= 0.7
            inject_substrates(t)

        # Biofilm-driven O₂ suppression
        oxygen = np.where((biofilm == 1) & (oxygen > 0.0008), oxygen * 0.9, oxygen)

        # Vectorized Biofilm formation
        new_biofilm = np.zeros_like(biofilm)
        for b_type in [CYANO, HET, NITROSO, DENO, NITOX, ALGAE, ACTINO, ALPHA, CILIAD]:
            mask = (bacteria == b_type).astype(int)
            neighbor_count = convolve2d(mask, kernel, mode='same', boundary='wrap')
            new_biofilm = np.where(mask & (neighbor_count >= 3), 1, new_biofilm)
        total_biofilm = np.sum(new_biofilm)
        if total_biofilm > 0.10 * N * N:
            death_chance = np.random.rand(N, N)
            new_biofilm = np.where(new_biofilm & (death_chance < 0.05), 0, new_biofilm)
        biofilm = new_biofilm

        # Compute spread limits based on carrying capacity
        spread_limits = {
            CYANO: max(0, 2200 - cyano_count),
            ALGAE: max(0, 1200 - algae_count),
            HET: max(0, 250 - het_count),
            NITROSO: max(0, 312 - nitroso_count),
            NITOX: max(0, 312 - nitox_count),
            DENO: max(0, 450 - deno_count),
            ACTINO: max(0, 30 - actino_count),
            ALPHA: max(0, 50 - alpha_count),
            CILIAD: max(0, 50 - ciliad_count)
        }

        # Count dormant neighbors
        dormant_mask = np.isin(bacteria, [DORMANT_CYANO, DORMANT_ALGAE, DORMANT_DENO]).astype(int)
        dormant_neighbors = convolve2d(dormant_mask, kernel, mode='same', boundary='wrap')

        # Precompute neighbor counts
        neighbor_counts = convolve2d((bacteria != EMPTY).astype(int), kernel, mode='same', boundary='wrap')
        cyano_algae_neighbors = convolve2d(np.isin(bacteria, [CYANO, ALGAE]).astype(int), kernel, mode='same', boundary='wrap')
        nitrifier_neighbors = convolve2d(np.isin(bacteria, [NITROSO, NITOX]).astype(int), kernel, mode='same', boundary='wrap')
        prey_neighbors = convolve2d(np.isin(bacteria, [CYANO, ALGAE]).astype(int), kernel, mode='same', boundary='wrap')

        # Contrast-aware growth suppression
        contrast_stress = np.mean(contrast_organic[-10:]) if len(contrast_organic) >= 10 else 0
        spread_modifier = np.exp(-10 * contrast_stress)

        # Dynamic CYANO allelopathy penalty
        allelopathy_base = np.ones((N, N))
        cyano_crowding = convolve2d((bacteria == CYANO).astype(int), kernel, mode='same', boundary='wrap')
        allelopathy_strength = np.clip((cyano_crowding - 2) / 4.0, 0, 1)
        allelopathy_pulse = harmonic_pulse(t)
        allelopathy_penalty = 1 - 0.5 * allelopathy_strength * (light > 0.8) * (allelopathy_pulse > 0)
        allelopathy_penalty_algae = 1 - 0.4 * allelopathy_strength * (light > 0.8) * (allelopathy_pulse > 0)

        # Vectorized Bacterial spread
        empty_cells = (bacteria == EMPTY) & (~inert_mask)
        new_bacteria = np.copy(bacteria)

        # Spread logic
        biofilm_bonus = np.where(biofilm == 1, 1.1, 1.0)
        spread_chance_map = np.random.rand(N, N)

        co2_penalty = np.where(co2 < 0.0015, 0.5, 1.0)
        light_penalty = np.where(light < 0.5, 0.5, 1.0)
        biofilm_penalty = np.where(biofilm == 1, 0.9, 1.0)

        dormancy_contagion = np.where(dormant_neighbors >= 3, 0.5, 1.0)

        cyano_algae_density_penalty = np.where(cyano_algae_neighbors > 5, 0.4, 1.0)

        grazing_penalty = 1.0 if cyano_count < 416 else 0.5

        effective_spread_chance_cyano = spread_chance_cyano * (0.5 if t < 400 else 1.0)

        metal_memory_boost = np.where(metal_memory > metal_memory_threshold, 1.5, 1.0)

        # CYANO spread
        co2_limitation_penalty = np.where(co2 < (0.06 + 0.01 * harmonic_pulse(t)), 0.5, 1.0)  # Reduced threshold from 0.08 to 0.06
        cyano_oxygen_boost = np.minimum(oxygen * 20, 2.0)
        effective_spread_cyano = (effective_spread_chance_cyano * (1 - 0.5 * memory) * spread_modifier * co2_penalty * light_penalty *
                                  biofilm_penalty * dormancy_contagion * cyano_algae_density_penalty * allelopathy_penalty *
                                  grazing_penalty * co2_limitation_penalty)
        cyano_spread = (empty_cells & (co2 > growth_threshold_cyano) &
                        (spread_chance_map < effective_spread_cyano * light * cyano_oxygen_boost * biofilm_bonus) &
                        (~soil_zone))
        if t < 3800:
            cyano_spread &= ~het_actino_safe_zone
            cyano_spread &= ~alpha_safe_zone
        cyano_spread_cells = np.where(cyano_spread)
        if len(cyano_spread_cells[0]) > spread_limits[CYANO]:
            indices = np.random.choice(len(cyano_spread_cells[0]), spread_limits[CYANO], replace=False)
            cyano_spread = np.zeros_like(cyano_spread, dtype=bool)
            cyano_spread[cyano_spread_cells[0][indices], cyano_spread_cells[1][indices]] = True
        new_bacteria[cyano_spread] = CYANO

        # ALGAE spread
        algae_oxygen_boost = np.minimum(oxygen * 20, 2.0)
        effective_spread_algae = spread_chance_algae * (1 - 0.5 * memory) * spread_modifier * co2_penalty * light_penalty * biofilm_penalty * dormancy_contagion * cyano_algae_density_penalty * allelopathy_penalty_algae
        algae_spread = empty_cells & (co2 > growth_threshold_algae) & (light > 0.6) & (spread_chance_map < effective_spread_algae * light * algae_oxygen_boost * biofilm_bonus) & (~soil_zone)
        if t < 3800:
            algae_spread &= ~het_actino_safe_zone
            algae_spread &= ~alpha_safe_zone
        algae_spread_cells = np.where(algae_spread)
        if len(algae_spread_cells[0]) > spread_limits[ALGAE]:
            indices = np.random.choice(len(algae_spread_cells[0]), spread_limits[ALGAE], replace=False)
            algae_spread = np.zeros_like(algae_spread, dtype=bool)
            algae_spread[algae_spread_cells[0][indices], algae_spread_cells[1][indices]] = True
        new_bacteria[algae_spread] = ALGAE

        # HET spread
        competition_penalty = np.where(cyano_algae_neighbors > 0, 0.95, 1.0)
        effective_spread_het = spread_chance_het * biofilm_bonus * (1 - memory) * spread_modifier * (1 - biofilm) * competition_penalty
        het_spread = empty_cells & (organic > growth_threshold_het) & (spread_chance_map < effective_spread_het) & (memory < 0.5) & (light < 0.7)
        if t < 800:
            het_spread &= ~(cyano_protection | algae_protection)
        het_spread_cells = np.where(het_spread)
        if len(het_spread_cells[0]) > spread_limits[HET]:
            indices = np.random.choice(len(het_spread_cells[0]), spread_limits[HET], replace=False)
            het_spread = np.zeros_like(het_spread, dtype=bool)
            het_spread[het_spread_cells[0][indices], het_spread_cells[1][indices]] = True
        new_bacteria[het_spread] = HET
        high_substrate_steps[het_spread] = 0

        # NITROSO spread
        nitroso_spread = empty_cells & (ammonia > growth_threshold_nitroso) & (spread_chance_map < spread_chance * np.minimum(oxygen * 100, 1.0) * (1 - np.abs(light - 0.5)) * 1.5 * biofilm_bonus * (1 - memory) * spread_modifier * metal_memory_boost) & (nitrite < 0.005) & (ammonia < 0.070)
        if t < 800:
            nitroso_spread &= ~(cyano_protection | algae_protection)
        nitroso_spread_cells = np.where(nitroso_spread)
        if len(nitroso_spread_cells[0]) > spread_limits[NITROSO]:
            indices = np.random.choice(len(nitroso_spread_cells[0]), spread_limits[NITROSO], replace=False)
            nitroso_spread = np.zeros_like(nitroso_spread, dtype=bool)
            nitroso_spread[nitroso_spread_cells[0][indices], nitroso_spread_cells[1][indices]] = True
        new_bacteria[nitroso_spread] = NITROSO
        high_substrate_steps[nitroso_spread] = 0

        # NITOX spread
        nitox_spread = empty_cells & (nitrite > growth_threshold_nitox) & (oxygen < 0.01) & (spread_chance_map < spread_chance * np.minimum(oxygen * 100, 1.0) * (1 - np.abs(light - 0.5)) * 1.5 * biofilm_bonus * (1 - memory) * spread_modifier) & (nitrite > 0.0002)
        if t < 800:
            nitox_spread &= ~(cyano_protection | algae_protection)
        nitox_spread_cells = np.where(nitox_spread)
        if len(nitox_spread_cells[0]) > spread_limits[NITOX]:
            indices = np.random.choice(len(nitox_spread_cells[0]), spread_limits[NITOX], replace=False)
            nitox_spread = np.zeros_like(nitox_spread, dtype=bool)
            nitox_spread[nitox_spread_cells[0][indices], nitox_spread_cells[1][indices]] = True
        new_bacteria[nitox_spread] = NITOX
        high_substrate_steps[nitox_spread] = 0

        # DENO spread
        deno_spread_bonus = np.where(nitrifier_neighbors >= 2, 1.2, 1.0)
        effective_spread_deno = spread_chance_deno * (1 - memory) * spread_modifier * deno_spread_bonus * metal_memory_boost
        deno_spread = empty_cells & (nitrate > 0.0002) & (oxygen < 0.002) & (spread_chance_map < effective_spread_deno)
        deno_spread_cells = np.where(deno_spread)
        if len(deno_spread_cells[0]) > spread_limits[DENO]:
            indices = np.random.choice(len(deno_spread_cells[0]), spread_limits[DENO], replace=False)
            deno_spread = np.zeros_like(deno_spread, dtype=bool)
            deno_spread[deno_spread_cells[0][indices], deno_spread_cells[1][indices]] = True
        new_bacteria[deno_spread] = DENO
        high_substrate_steps[deno_spread] = 0

        # ACTINO spread
        actino_inhibition = 1 - (cyano_count + algae_count) / (N * N * 0.05)
        actino_inhibition = max(0, min(1, actino_inhibition))
        effective_spread_actino = spread_chance_actino * (1 - memory) * spread_modifier * actino_inhibition
        actino_spread = empty_cells & (organic > growth_threshold_actino) & (spread_chance_map < effective_spread_actino)
        if t < 3800:
            actino_spread &= ~(cyano_protection | algae_protection | alpha_safe_zone)
        actino_spread_cells = np.where(actino_spread)
        if len(actino_spread_cells[0]) > spread_limits[ACTINO]:
            indices = np.random.choice(len(actino_spread_cells[0]), spread_limits[ACTINO], replace=False)
            actino_spread = np.zeros_like(actino_spread, dtype=bool)
            actino_spread[actino_spread_cells[0][indices], actino_spread_cells[1][indices]] = True
        new_bacteria[actino_spread] = ACTINO
        high_substrate_steps[actino_spread] = 0

        # ALPHA spread
        alpha_modifier = 1 + min((ammonia.mean() + nitrite.mean()) * 600, 4.0) + 0.5 * harmonic_pulse(t)
        alpha_modifier = np.clip(alpha_modifier, 0, 5)
        effective_spread_alpha = spread_chance_alpha * (1 - memory) * spread_modifier * alpha_modifier
        alpha_spread = empty_cells & (organic > growth_threshold_alpha) & (spread_chance_map < effective_spread_alpha) & (~soil_zone)
        if t < 3800:
            alpha_spread &= ~(cyano_protection | algae_protection | het_actino_safe_zone)
        alpha_spread_cells = np.where(alpha_spread)
        if len(alpha_spread_cells[0]) > spread_limits[ALPHA]:
            indices = np.random.choice(len(alpha_spread_cells[0]), spread_limits[ALPHA], replace=False)
            alpha_spread = np.zeros_like(alpha_spread, dtype=bool)
            alpha_spread[alpha_spread_cells[0][indices], alpha_spread_cells[1][indices]] = True
        new_bacteria[alpha_spread] = ALPHA
        high_substrate_steps[alpha_spread] = 0

        # CILIAD spread
        effective_spread_ciliad = spread_chance_ciliad
        ciliad_spread = (bacteria == EMPTY) & (organic > 0.001) & (spread_chance_map < effective_spread_ciliad)
        ciliad_spread_cells = np.where(ciliad_spread)
        if len(ciliad_spread_cells[0]) > spread_limits[CILIAD]:
            indices = np.random.choice(len(ciliad_spread_cells[0]), spread_limits[CILIAD], replace=False)
            ciliad_spread = np.zeros_like(ciliad_spread, dtype=bool)
            ciliad_spread[ciliad_spread_cells[0][indices], ciliad_spread_cells[1][indices]] = True
        new_bacteria[ciliad_spread] = CILIAD

        bacteria = new_bacteria
        bacteria[inert_mask] = EMPTY

        # DOM and NO3- release
        if cyano_death > 0:
            death_mask = (bacteria == CYANO) & (new_bacteria == EMPTY)
            organic[death_mask] += 0.002 * cyano_death / (N * N)
            nitrate[death_mask] += 0.001 * cyano_death / (N * N)
        if algae_death > 0:
            death_mask = (bacteria == ALGAE) & (new_bacteria == EMPTY)
            organic[death_mask] += 0.002 * algae_death / (N * N)
            nitrate[death_mask] += 0.0005 * algae_death / (N * N)
        if alpha_count > 0:
            death_mask = (bacteria == ALPHA) & (new_bacteria == EMPTY)
            nitrate[death_mask] += 0.001 * alpha_count / (N * N)

        # Bacterial metabolism and survival
        for y in range(N):
            for x in range(N):
                if inert_mask[y, x]:
                    continue
                b = bacteria[y, x]
                depth_factor = [1.0, 0.9, 0.8, 0.7][depth_layer[y, x]]
                ph_modifier = max(0.3, 1.0 - abs(ph[y, x] - 7.0) / 2.0) * depth_factor
                if b == HET and organic[y, x] > organic_carrying_capacity:
                    high_substrate_steps[y, x] += 1
                elif b == NITROSO and ammonia[y, x] > ammonia_carrying_capacity:
                    high_substrate_steps[y, x] += 1
                elif b == NITOX and nitrite[y, x] > nitrite_carrying_capacity:
                    high_substrate_steps[y, x] += 1
                elif b == DENO and nitrate[y, x] > nitrate_carrying_capacity:
                    high_substrate_steps[y, x] += 1
                else:
                    high_substrate_steps[y, x] = 0
                if high_substrate_steps[y, x] > max_high_substrate_steps:
                    ph_modifier = min(ph_modifier, efficiency_cap)

                if organic[y, x] > 0.5 or ammonia[y, x] > 0.1:
                    ph_modifier *= 0.6

                if organic[y, x] > 4.0:
                    if b == HET:
                        ph_modifier *= 0.6
                    oxygen[y, x] *= 0.9
                    co2[y, x] += 0.002

                if nitrate[y, x] > 0.0003:
                    ph_modifier *= 0.5

                enzymatic_modifier = 1.0
                if b in required_threshold:
                    threshold = required_threshold[b]
                    if micronutrient[y, x] < threshold:
                        enzymatic_modifier = 0.1
                    else:
                        enzymatic_modifier = min(micronutrient[y, x] * scaling_factor, 1.0) * depth_factor

                if dormant_neighbors[y, x] >= 3 or depth_layer[y, x] >= 2:
                    if b == CYANO and len(contrast_cyano) > 0 and contrast_cyano[-1] < 0.002 and memory[y, x] > 0.5:
                        new_bacteria[y, x] = DORMANT_CYANO
                        dormant_steps[y, x] = 0
                        cyano_death += 1
                    elif b == ALGAE and len(contrast_algae) > 0 and contrast_algae[-1] < 0.002 and memory[y, x] > 0.5:
                        new_bacteria[y, x] = DORMANT_ALGAE
                        dormant_steps[y, x] = 0
                        algae_death += 1
                    elif b == DENO and len(contrast_deno) > 0 and contrast_deno[-1] < 0.002 and memory[y, x] > 0.5:
                        new_bacteria[y, x] = DORMANT_DENO
                        dormant_steps[y, x] = 0
                        deno_death += 1

                if b == CYANO:
                    if ph[y, x] < 6.5 or ph[y, x] > 8.0:
                        continue
                    if oxygen[y, x] > dormancy_oxygen_threshold and light[y, x] > 0.65:
                        new_bacteria[y, x] = DORMANT_CYANO
                        dormant_steps[y, x] = 0
                        cyano_death += 1
                    elif co2[y, x] > photo_rate * light[y, x] and np.random.rand() < ph_modifier:
                        nitrogen_available = (ammonia[y, x] > 0.0002) and (nitrate[y, x] > 0.0005)
                        if nitrogen_available:
                            co2[y, x] -= photo_rate * light[y, x]
                            organic[y, x] += sugar_yield_cyano * light[y, x]
                            oxygen[y, x] += 0.001 * light[y, x]  # Further reduced from 0.0015
                            if light[y, x] > 0.9:
                                organic[y, x] += 0.010
                                organic_prod += 0.010
                                ammonia[y, x] += 0.0002
                                ammonia_prod += 0.0002
                            organic_prod += sugar_yield_cyano * light[y, x]
                            oxygen_prod += 0.001 * light[y, x]
                            co2_cons += photo_rate * light[y, x]
                            cyano_growth += 1
                    if co2[y, x] < survival_threshold_cyano:
                        new_bacteria[y, x] = EMPTY
                        cyano_death += 1
                elif b == DORMANT_CYANO:
                    dormant_steps[y, x] += 1
                    adaptive_dormancy_limit = int(120 * (1 - memory[y, x])) + 10
                    if dormant_steps[y, x] > adaptive_dormancy_limit:
                        new_bacteria[y, x] = EMPTY
                        dormant_steps[y, x] = 0
                        cyano_death += 1
                    elif (co2[y, x] > 0.0025 and oxygen[y, x] < reactivation_oxygen_threshold * enzymatic_modifier and
                          light[y, x] > 0.6 and abs(ph[y, x] - 7.0) < 0.5):
                        new_bacteria[y, x] = CYANO
                        dormant_steps[y, x] = 0
                        cyano_growth += 1
                elif b == ALGAE:
                    if ph[y, x] < 6.5 or ph[y, x] > 8.0:
                        continue
                    if oxygen[y, x] > dormancy_oxygen_threshold and light[y, x] > 0.65:
                        new_bacteria[y, x] = DORMANT_ALGAE
                        dormant_steps[y, x] = 0
                        algae_death += 1
                    elif co2[y, x] > photo_rate * light[y, x] and np.random.rand() < ph_modifier:
                        nitrogen_available = (ammonia[y, x] > 0.0002) and (nitrate[y, x] > 0.0005)
                        algae_ammonia_boost = min(ammonia[y, x] * 50, 1.5)
                        if nitrogen_available:
                            co2[y, x] -= photo_rate * light[y, x]
                            organic[y, x] += sugar_yield_algae * light[y, x] * algae_ammonia_boost
                            oxygen[y, x] += 0.001 * light[y, x]  # Further reduced from 0.0015
                            if light[y, x] > 0.9:
                                organic[y, x] += 0.002
                                organic_prod += 0.002
                            organic_prod += sugar_yield_algae * light[y, x] * algae_ammonia_boost
                            oxygen_prod += 0.001 * light[y, x]
                            co2_cons += photo_rate * light[y, x]
                            algae_growth += 1
                    if co2[y, x] < survival_threshold_algae:
                        new_bacteria[y, x] = EMPTY
                        algae_death += 1
                elif b == DORMANT_ALGAE:
                    dormant_steps[y, x] += 1
                    adaptive_dormancy_limit = int(120 * (1 - memory[y, x])) + 10
                    if dormant_steps[y, x] > adaptive_dormancy_limit:
                        new_bacteria[y, x] = EMPTY
                        dormant_steps[y, x] = 0
                        algae_death += 1
                    elif (co2[y, x] > 0.0025 and oxygen[y, x] < reactivation_oxygen_threshold * enzymatic_modifier and
                          light[y, x] > 0.6 and abs(ph[y, x] - 7.0) < 0.5):
                        new_bacteria[y, x] = ALGAE
                        dormant_steps[y, x] = 0
                        algae_growth += 1
                elif b == HET:
                    if ph[y, x] < 6.5 or ph[y, x] > 7.8 or abs(ph[y, x] - 7.0) > 0.5:
                        new_bacteria[y, x] = EMPTY
                        het_death += 1
                        continue
                    if t > 1000 and ammonia[y, x] > 0.080 and np.random.rand() < 0.15:
                        new_bacteria[y, x] = EMPTY
                        het_death += 1
                        continue
                    if organic[y, x] < 0.001:
                        if np.random.rand() < 0.5:
                            new_bacteria[y, x] = EMPTY
                            het_death += 1
                            continue
                    dom_lability = dom_lability_cyano if cyano_count > algae_count else dom_lability_algae
                    het_dom_modifier = dom_lability * 0.5 + 0.5
                    if organic[y, x] > respiration_rate and oxygen[y, x] > survival_threshold_het and np.random.rand() < ph_modifier * het_dom_modifier * enzymatic_modifier:
                        micronutrient_usage = 0.000001
                        micronutrient[y, x] = max(0, micronutrient[y, x] - micronutrient_usage)
                        metal_memory[y, x] += micronutrient_usage
                        organic[y, x] -= respiration_rate
                        oxygen[y, x] -= 0.006
                        co2[y, x] += 0.0005
                        ammonia[y, x] += ammonia_release
                        organic_cons += respiration_rate
                        oxygen_cons += 0.006
                        co2_prod += 0.0005
                        ammonia_prod += ammonia_release
                        het_growth += 1
                    elif organic[y, x] > respiration_rate and oxygen[y, x] <= survival_threshold_het and depth_layer[y, x] == 3 and nitrate[y, x] > 0.0001 and np.random.rand() < ph_modifier * het_dom_modifier * enzymatic_modifier:
                        organic[y, x] -= respiration_rate * 0.8
                        nitrate[y, x] -= 0.0005
                        nitrite[y, x] += 0.0003
                        co2[y, x] += 0.0004
                        ammonia[y, x] += ammonia_release * 0.8
                        organic_cons += respiration_rate * 0.8
                        nitrate_cons += 0.0005
                        nitrite_prod += 0.0003
                        co2_prod += 0.0004
                        ammonia_prod += ammonia_release * 0.8
                        het_growth += 1
                    elif enzymatic_modifier < 0.2 and organic[y, x] > 0.005:
                        organic[y, x] -= 0.75 * respiration_rate
                        oxygen[y, x] -= 0.75 * 0.006
                        co2[y, x] += 0.75 * 0.0005
                        ammonia[y, x] += 0.75 * ammonia_release
                        organic_cons += 0.75 * respiration_rate
                        oxygen_cons += 0.75 * 0.006
                        co2_prod += 0.75 * 0.0005
                        ammonia_prod += 0.75 * ammonia_release
                        het_growth += 1
                    elif enzymatic_modifier < 0.2:
                        organic[y, x] -= 0.5 * respiration_rate
                        co2[y, x] += 0.0003
                        organic_cons += 0.5 * respiration_rate
                        co2_prod += 0.0003
                elif b == NITROSO:
                    if ph[y, x] < 6.5 or ph[y, x] > 7.8:
                        new_bacteria[y, x] = EMPTY
                        nitroso_death += 1
                        continue
                    if nitrate[y, x] > 0.015 and np.random.rand() < 0.3:
                        new_bacteria[y, x] = EMPTY
                        nitroso_death += 1
                        continue
                    if ammonia[y, x] > oxidation_rate and oxygen[y, x] > 0.00003 and np.random.rand() < ph_modifier * enzymatic_modifier:
                        micronutrient_usage = 0.000001
                        micronutrient[y, x] = max(0, micronutrient[y, x] - micronutrient_usage)
                        metal_memory[y, x] += micronutrient_usage
                        ammonia[y, x] -= oxidation_rate
                        oxygen[y, x] -= 0.002
                        nitrite[y, x] += nitroso_nitrate_boost
                        nitrate[y, x] += 0.003
                        ammonia_cons += oxidation_rate
                        oxygen_cons += 0.002
                        nitrite_prod += nitroso_nitrate_boost
                        nitrate_prod += 0.003
                        nitroso_growth += 1
                    elif enzymatic_modifier < 0.2:
                        ammonia[y, x] -= 0.5 * oxidation_rate
                        ammonia_cons += 0.5 * oxidation_rate
                    if ammonia[y, x] < survival_threshold_nitroso:
                        new_bacteria[y, x] = EMPTY
                        nitroso_death += 1
                elif b == NITOX:
                    if ph[y, x] < 6.5 or ph[y, x] > 7.8:
                        new_bacteria[y, x] = EMPTY
                        nitox_death += 1
                        continue
                    if nitrate[y, x] > 0.015 and np.random.rand() < 0.3:
                        new_bacteria[y, x] = EMPTY
                        nitox_death += 1
                        continue
                    if nitrite[y, x] > growth_threshold_nitox and oxygen[y, x] > 0.00002 and np.random.rand() < ph_modifier * enzymatic_modifier:
                        micronutrient_usage = 0.000001
                        micronutrient[y, x] = max(0, micronutrient[y, x] - micronutrient_usage)
                        metal_memory[y, x] += micronutrient_usage
                        nitrite[y, x] -= 0.002
                        oxygen[y, x] -= 0.002
                        nitrate[y, x] += 2.200  # Increased from 2.000
                        nitrite_cons += 0.002
                        oxygen_cons += 0.002
                        nitrate_prod += 2.200
                        nitox_growth += 1
                    elif enzymatic_modifier < 0.2:
                        nitrite[y, x] -= 0.001
                        nitrite_cons += 0.001
                    if nitrite[y, x] < survival_threshold_nitox:
                        new_bacteria[y, x] = EMPTY
                        nitox_death += 1
                elif b == DENO:
                    if ph[y, x] < 6.5 or ph[y, x] > 7.8:
                        new_bacteria[y, x] = EMPTY
                        deno_death += 1
                        continue
                    if oxygen[y, x] > 0.00005 * enzymatic_modifier:
                        new_bacteria[y, x] = DORMANT_DENO
                        dormant_steps[y, x] = 0
                        deno_death += 1
                        continue
                    death_prob = 1.0 if nitrifier_neighbors[y, x] < 2 else 0.5
                    nitrate_consumption = 0.0003 if depth_layer[y, x] == 3 else 0.0005
                    if nitrate[y, x] > growth_threshold_deno and np.random.rand() < ph_modifier * enzymatic_modifier:
                        micronutrient_usage = 0.000001
                        micronutrient[y, x] = max(0, micronutrient[y, x] - micronutrient_usage)
                        metal_memory[y, x] += micronutrient_usage
                        nitrate[y, x] -= nitrate_consumption
                        co2[y, x] -= 0.001
                        co2[y, x] = max(0, co2[y, x])
                        oxygen[y, x] += 0.0005
                        nitrate_cons += nitrate_consumption
                        oxygen_prod += 0.0005
                        co2_cons += 0.001
                        deno += 1
                    elif enzymatic_modifier < 0.2:
                        nitrate[y, x] -= 0.0005
                        nitrite[y, x] += 0.0003
                        co2[y, x] += 0.0001
                        nitrate_cons += 0.0005
                        nitrite_prod += 0.0003
                        co2_prod += 0.0001
                    elif np.random.rand() < death_prob:
                        new_bacteria[y, x] = EMPTY
                        deno_death += 1
                        continue
                elif b == DORMANT_DENO:
                    dormant_steps[y, x] += 1
                    if low_oxygen_steps[y, x] > 5:
                        dormant_steps[y, x] = 0
                    adaptive_dormancy_limit = int(120 * (1 - memory[y, x])) + 10
                    if dormant_steps[y, x] > adaptive_dormancy_limit:
                        new_bacteria[y, x] = EMPTY
                        dormant_steps[y, x] = 0
                        deno_death += 1
                    elif low_oxygen_steps[y, x] >= 2 and nitrate[y, x] > 0.00005:
                        new_bacteria[y, x] = DENO
                        dormant_steps[y, x] = 0
                        low_oxygen_steps[y, x] = 0
                        deno += 1
                elif b == ACTINO:
                    if ph[y, x] < 6.2 or ph[y, x] > 7.8:
                        new_bacteria[y, x] = EMPTY
                        actino_death += 1
                        continue
                    if organic[y, x] < survival_threshold_actino:
                        new_bacteria[y, x] = EMPTY
                        actino_death += 1
                        continue
                    if organic[y, x] > growth_threshold_actino and np.random.rand() < ph_modifier * actino_inhibition:
                        actino_growth += 1
                elif b == ALPHA:
                    if ph[y, x] < 6.0 or ph[y, x] > 7.8:
                        new_bacteria[y, x] = EMPTY
                        alpha_death += 1
                        continue
                    if organic[y, x] < survival_threshold_alpha:
                        new_bacteria[y, x] = EMPTY
                        alpha_death += 1
                        continue
                    if organic[y, x] > growth_threshold_alpha and np.random.rand() < ph_modifier * alpha_modifier[y, x]:
                        alpha_growth += 1
                elif b == CILIAD:
                    if ph[y, x] < 6.4 or oxygen[y, x] < 0.00003:
                        new_bacteria[y, x] = EMPTY
                        ciliad_death += 1
                        continue
                    if prey_neighbors[y, x] >= 2 and np.random.rand() < 0.03:
                        prey_region = np.zeros((N, N), dtype=bool)
                        y_start, y_end = max(0, y-1), min(N, y+2)
                        x_start, x_end = max(0, x-1), min(N, x+2)
                        prey_region[y_start:y_end, x_start:x_end] = np.isin(bacteria[y_start:y_end, x_start:x_end], [CYANO, ALGAE])
                        prey_coords = np.where(prey_region)
                        if len(prey_coords[0]) > 0:
                            idx = np.random.randint(len(prey_coords[0]))
                            prey_y, prey_x = prey_coords[0][idx], prey_coords[1][idx]
                            if bacteria[prey_y, prey_x] == CYANO:
                                cyano_death += 1
                            elif bacteria[prey_y, prey_x] == ALGAE:
                                algae_death += 1
                            new_bacteria[prey_y, prey_x] = EMPTY
                            organic[y, x] += 0.007
                            ammonia[y, x] += 0.00005
                            nitrate[y, x] += 0.0005
                            oxygen[y, x] -= 0.001
                            ciliad_growth += 1

        bacteria = new_bacteria
        bacteria[inert_mask] = EMPTY

                # Compute ContrastIndex
        contrast_cyano.append(abs(cyano_growth - cyano_death) / (N * N))
        contrast_algae.append(abs(algae_growth - algae_death) / (N * N))
        contrast_het.append(abs(het_growth - het_death) / (N * N))
        contrast_nitroso.append(abs(nitroso_growth - nitroso_death) / (N * N))
        contrast_nitox.append(abs(nitox_growth - nitox_death) / (N * N))
        contrast_deno.append(abs(deno - deno_death) / (N * N))
        contrast_actino.append(abs(actino_growth - actino_death) / (N * N))
        contrast_alpha.append(abs(alpha_growth - alpha_death) / (N * N))
        contrast_ciliad.append(abs(ciliad_growth - ciliad_death) / (N * N))
        contrast_organic.append(abs(organic_prod - organic_cons) / (N * N))
        contrast_ammonia.append(abs(ammonia_prod - ammonia_cons) / (N * N))
        contrast_nitrite.append(abs(nitrite_prod - nitrite_cons) / (N * N))
        contrast_nitrate.append(abs(nitrate_prod - nitrate_cons) / (N * N))
        contrast_oxygen.append(abs(oxygen_prod - oxygen_cons) / (N * N))
        contrast_co2.append(abs(co2_prod - co2_cons) / (N * N))

        # Apply TFT logic
        if t % 10 == 0:
            bacteria, organic, organic_prod, ammonia, ammonia_prod, ph, siderophore = apply_tft_logic(
                t, bacteria, organic, organic_prod, ammonia, ammonia_prod, co2, light, dom_refractory, ph,
                contrast_cyano, contrast_oxygen, contrast_nitrate, siderophore, harmonic_pulse, kernel
            )

        # Log and store data for graphing
        if t in graph_steps:
            log_msg = (f'Step {t}: CYANO={np.sum(bacteria == CYANO)}, ALGAE={np.sum(bacteria == ALGAE)}, '
                       f'HET={np.sum(bacteria == HET)}, NITROSO={np.sum(bacteria == NITROSO)}, NITOX={np.sum(bacteria == NITOX)}, DENO={np.sum(bacteria == DENO)}, '
                       f'ACTINO={np.sum(bacteria == ACTINO)}, ALPHA={np.sum(bacteria == ALPHA)}, CILIAD={np.sum(bacteria == CILIAD)}, '
                       f'CO2={co2.mean():.4f}, Biofilm={biofilm.mean():.4f}, Organic={organic.mean():.4f}, '
                       f'Max Organic={np.max(organic):.4f}, NH3={ammonia.mean():.4f}, NO2-={nitrite.mean():.4f}, NO3-={nitrate.mean():.4f}, O2={oxygen.mean():.4f}, pH={ph.mean():.2f}')
            log_messages.append(log_msg)
            print(log_msg)

            graph_data['CYANO'].append(np.sum(bacteria == CYANO))
            graph_data['ALGAE'].append(np.sum(bacteria == ALGAE))
            graph_data['HET'].append(np.sum(bacteria == HET))
            graph_data['NITROSO'].append(np.sum(bacteria == NITROSO))
            graph_data['NITOX'].append(np.sum(bacteria == NITOX))
            graph_data['DENO'].append(np.sum(bacteria == DENO))
            graph_data['ACTINO'].append(np.sum(bacteria == ACTINO))
            graph_data['ALPHA'].append(np.sum(bacteria == ALPHA))
            graph_data['CILIAD'].append(np.sum(bacteria == CILIAD))
            graph_data['Steps'].append(t)

        # Store bacteria grid for spatial plotting
        if t in spatial_plot_steps:
            spatial_data[t] = bacteria.copy()

except KeyboardInterrupt:
    print("Simulation interrupted by user.")
except Exception as e:
    print(f"Simulation failed with error: {e}")
finally:
    # Write logs to a file
    with open('simulation_logs.txt', 'w') as f:
        for msg in log_messages:
            f.write(msg + '\n')

    # Spatial plotting
    fig, axes = plt.subplots(len(spatial_plot_steps), len(['CYANO', 'ALGAE', 'HET', 'NITROSO', 'NITOX', 'DENO', 'ACTINO', 'ALPHA', 'CILIAD']), figsize=(20, 10), constrained_layout=True)
    microbes = ['CYANO', 'ALGAE', 'HET', 'NITROSO', 'NITOX', 'DENO', 'ACTINO', 'ALPHA', 'CILIAD']
    microbe_ids = [CYANO, ALGAE, HET, NITROSO, NITOX, DENO, ACTINO, ALPHA, CILIAD]

    for i, step in enumerate(spatial_plot_steps):
        for j, (microbe, microbe_id) in enumerate(zip(microbes, microbe_ids)):
            ax = axes[i, j]
            bacteria_grid = spatial_data.get(step, np.zeros((N, N)))
            presence = (bacteria_grid == microbe_id).astype(int)
            im = ax.imshow(presence, cmap='viridis', vmin=0, vmax=1)
            if i == 0:
                ax.set_title(microbe)
            if j == 0:
                ax.set_ylabel(f'Step {step}')
            ax.set_xticks([])
            ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Presence')

    plt.savefig('spatial_distribution.png')
    plt.show()

    # Plot population dynamics over time (line plot)
    plt.figure(figsize=(10, 6))
    for microbe in ['CYANO', 'ALGAE', 'HET', 'NITROSO', 'NITOX', 'DENO', 'ACTINO', 'ALPHA', 'CILIAD']:
        plt.plot(graph_data['Steps'], graph_data[microbe], label=microbe, marker='o')
    plt.xlabel('Timestep')
    plt.ylabel('Population')
    plt.title('Microbe Population Dynamics Over Time')
    plt.legend()
    plt.grid(True)
    plt.savefig('population_dynamics.png')
    plt.show()