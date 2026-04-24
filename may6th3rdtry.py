import numpy as np
from scipy.signal import convolve2d

# Grid and time
N = 125
timesteps = 4000
log_interval = 300
dt = 0.01

# Cell states
EMPTY, CYANO, HET, NITROSO, DENO, DORMANT_CYANO, NITOX, DORMANT_DENO, ALGAE, DORMANT_ALGAE, ACTINO, ALPHA, CILIAD = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12

# Initialize bacteria grid
bacteria = np.zeros((N, N), dtype=int)

# Define inert patches (10% of grid, ~1563 cells)
np.random.seed(42)  # For reproducibility
inert_mask = np.zeros((N, N), dtype=bool)
num_inert_cells = int(0.1 * N * N)  # 10% of grid
inert_indices = np.random.choice(N * N, num_inert_cells, replace=False)
inert_mask.flat[inert_indices] = True

# Define soil zone (rows 115–124)
soil_zone = np.zeros((N, N), dtype=bool)
soil_zone[115:125, :] = True
inert_mask[soil_zone] = True  # Soil zone is fully inert

# Define depth layers (0–3)
depth_layer = np.zeros((N, N), dtype=int)
depth_layer[0:42, :] = 0  # Surface (rows 0–41)
depth_layer[42:84, :] = 1  # Mid-depth (rows 42–83)
depth_layer[84:115, :] = 2  # Deep water (rows 84–114)
depth_layer[115:125, :] = 3  # Soil (rows 115–124)

# Initialize bacteria in non-inert areas
bacteria[57:62, 57:62] = CYANO  # 5x5 patch (25 cells)
bacteria[85:90, 85:90] = ALGAE  # 5x5 patch (25 cells)
bacteria[12:17, 12:17] = HET  # Increased to 5x5 patch (25 cells)
bacteria[25:30, 25:30] = HET  # Second 5x5 patch (25 cells)
bacteria[25, 25] = NITROSO
bacteria[37, 37] = DENO
bacteria[100, 25] = DENO
bacteria[18, 100] = DENO
bacteria[30, 30] = NITOX
bacteria[5, 5] = ACTINO
bacteria[105, 105] = ALPHA
bacteria[7:12, 7:12] = CILIAD  # 5x5 patch (25 cells)

# Set bacteria in inert areas to EMPTY
bacteria[inert_mask] = EMPTY

# Environment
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
dormant_steps = np.zeros((N, N), dtype=int)
high_substrate_steps = np.zeros((N, N), dtype=int)
biofilm = np.zeros((N, N), dtype=int)
memory = np.zeros((N, N))
low_oxygen_steps = np.zeros((N, N), dtype=int)

# Micronutrient field (Fe, Mo, Cu, etc.) - Increased initial patches
micronutrient = np.full((N, N), 0.00001)  # Low baseline
micronutrient[25:29, 25:29] = 0.0002
micronutrient[37:41, 37:41] = 0.0002
micronutrient[100:104, 25:29] = 0.0002
micronutrient[18:22, 100:104] = 0.0002
D_micronutrient = 0.01  # Diffusion coefficient

# Siderophore field for active scavenging
siderophore = np.zeros((N, N))

# Metal memory field to track usage
metal_memory = np.zeros((N, N))
metal_memory_threshold = 0.0001  # Threshold for colonization boost

# Micronutrient thresholds for enzymatic activity
required_threshold = {
    HET: 0.000002,
    NITROSO: 0.000003,
    NITOX: 0.000004,
    DENO: 0.000005,
}
scaling_factor = 2000  # Converts micronutrient to percent efficiency

# Boost initial CO₂ for CYANO and ALGAE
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

# List to store log messages
log_messages = []

# Parameters
photo_rate = 0.003  # Reduced from 0.004
sugar_yield_cyano = 0.3
sugar_yield_algae = 0.3
dom_lability_cyano = 0.9
dom_lability_algae = 0.4
respiration_rate = 0.005
ammonia_release = 0.2
oxidation_rate = 0.001
growth_threshold_cyano = 0.002
growth_threshold_algae = 0.002
growth_threshold_het = 0.005
growth_threshold_nitroso = 0.0005
growth_threshold_nitox = 0.0002
growth_threshold_deno = 0.0002
growth_threshold_actino = 0.0005
growth_threshold_alpha = 0.0003
spread_chance_cyano = 0.015
spread_chance_algae = 0.025
spread_chance = 0.007
spread_chance_het = 0.0005
spread_chance_actino = 0.005
spread_chance_alpha = 0.012  # Increased from 0.008
spread_chance_ciliad = 0.0003  # Reduced from 0.0005
b_cyano = 0.05
b_algae = 0.05
b_het = 0.3
b_nitroso = 0.05
b_nitox = 0.05
b_deno = 0.1
b_actino = 0.05
b_alpha = 0.05
k_contrast = 2.0
survival_threshold_cyano = 0.001
survival_threshold_algae = 0.001
survival_threshold_het = 0.0005
survival_threshold_nitroso = 0.0002
survival_threshold_nitox = 0.0002
survival_threshold_deno = 0.0005
survival_threshold_actino = 0.0002
survival_threshold_alpha = 0.0002
D_co2 = 0.05
D_organic = 0.02
D_ammonia = 0.008
D_oxygen = 0.02
D_nitrite = 0.01
D_nitrate = 0.001
D_ph = 0.0005
decay_organic = 0.002  # Reduced from 0.003
decay_ammonia = 0.000005
decay_oxygen = 0.00001
decay_nitrite = 0.000005
decay_nitrate = 0.000001
co2_replenish = 0.001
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

# Seed organic patches
organic[12:16, 12:16] = 0.030
organic[55:59, 55:59] = 0.030
organic[87:91, 87:91] = 0.030

# Kernel for neighbor counting (for biofilm and spread)
kernel = np.ones((3, 3))
kernel[1, 1] = 0  # Exclude center

# Protection regions for CYANO and ALGAE
cyano_protection = np.zeros((N, N), dtype=bool)
algae_protection = np.zeros((N, N), dtype=bool)
cyano_protection[52:67, 52:67] = True
algae_protection[80:95, 80:95] = True

# Protection zones for HET and ACTINO seeding
het_actino_safe_zone = np.zeros((N, N), dtype=bool)
het_actino_safe_zone[20:25, 20:25] = True
het_actino_safe_zone[100:105, 100:105] = True

# Laplacian for diffusion
def laplacian(field):
    return (
        -4 * field +
        np.roll(field, 1, axis=0) + np.roll(field, -1, axis=0) +
        np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1)
    )

# Substrate injection with harmonic modulation
def inject_substrates(t):
    pulse = harmonic_pulse(t)
    organic[10:15, 10:15] += 0.005 + pulse[10:15, 10:15] * 0.0005
    ammonia[22:27, 22:27] += 0.001 + pulse[22:27, 22:27] * 0.0002
    organic[100:105, 100:105] += 0.005 + pulse[100:105, 100:105] * 0.0005
    organic[75:80, 25:30] += 0.005 + pulse[75:80, 25:30] * 0.0005
    ammonia[50:55, 50:55] += 0.002 + pulse[50:55, 50:55] * 0.0002
    if len(contrast_oxygen) >= 10 and np.mean(contrast_oxygen[-10:]) < 0.002 and ph.mean() < 7.2:
        oxygen[57:62, 57:62] += harmonic_pulse(t)[57:62, 57:62] * 0.001

# Consolidated TFT Logic Function
def apply_tft_logic(t, bacteria, new_bacteria, organic, organic_prod, ammonia, ammonia_prod, co2, light, dom_refractory, ph, contrast_cyano, contrast_oxygen, contrast_nitrate, siderophore, harmonic_pulse, kernel):
    # 1. Gradient-Based CYANO Mortality (Φπε Harmonic Stress)
    gradient_field = np.gradient(harmonic_pulse(t))
    gradient_intensity = np.sqrt(gradient_field[0]**2 + gradient_field[1]**2)
    cyano_stress = gradient_intensity > 0.4
    cyano_density = convolve2d((bacteria == CYANO).astype(int), kernel, mode='same', boundary='wrap')
    cyano_density_stress = cyano_density > 5  # Target dense CYANO patches
    if np.any(cyano_stress & cyano_density_stress):
        death_chance = np.random.rand(N, N)
        new_bacteria[(bacteria == CYANO) & (death_chance < 0.4) & cyano_stress & cyano_density_stress] = EMPTY

    # 2. Organic Leakage from CYANO for HET (Phase-Windowing Feedback)
    organic_leakage_mask = (light > 0.9) & (co2 > 0.08)
    organic[organic_leakage_mask] += 0.0005
    organic_prod += np.sum(organic_leakage_mask) * 0.0005

    # 3. Pulsed Ammonia Production for Nitrogen Cycle (Phase-Linked Feedback)
    ammonia_pulse = 0.0008 + 0.0002 * harmonic_pulse(t)
    ammonia_pulse_mask = (bacteria == CYANO) & (light > 0.6) & (co2 > 0.05)  # Apply during active photosynthesis
    ammonia[ammonia_pulse_mask] += ammonia_pulse[ammonia_pulse_mask]
    ammonia_prod += np.sum(ammonia_pulse[ammonia_pulse_mask])

    # 4. Decay-Rate-Triggered DOM Recall (Ω-Memory Flux)
    if len(contrast_cyano) >= 10:
        decay_rate = np.mean(np.diff(contrast_cyano[-10:]))
        if decay_rate < 0:  # CYANO population is declining
            organic += dom_refractory * 0.1

    # 5. Light-Organic-Coupled pH Damping (C-Axis Stability)
    pH_phase = harmonic_pulse(t) * (light > 0.6) * (organic > 0.0001)
    ph += 0.01 * pH_phase * np.exp(-np.abs(ph - 7.0))

    # 6. Oscillatory Siderophore Feedback (Λ_micro ∈ A/B)
    if t % 100 == 0 and len(contrast_oxygen) > 0 and len(contrast_nitrate) > 0:
        Λ_micro = harmonic_pulse(t)
        siderophore += Λ_micro * (
            (contrast_oxygen[-1] < 0.002) * 0.0001 +
            (contrast_nitrate[-1] < 0.0001) * 0.00005
        )

    return new_bacteria, organic, organic_prod, ammonia, ammonia_prod, ph, siderophore

# Main simulation loop
for t in range(timesteps):
    # Initialize growth and death counters for ContrastIndex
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

    # Compute population counts for all bacteria types at the start
    cyano_count = np.sum(bacteria == CYANO)
    algae_count = np.sum(bacteria == ALGAE)
    het_count = np.sum(bacteria == HET)
    nitroso_count = np.sum(bacteria == NITROSO)
    nitox_count = np.sum(bacteria == NITOX)
    deno_count = np.sum(bacteria == DENO)
    actino_count = np.sum(bacteria == ACTINO)
    alpha_count = np.sum(bacteria == ALPHA)
    ciliad_count = np.sum(bacteria == CILIAD)

    # Harmonic light modulation (reduced intensity)
    light = 0.5 + 0.3 * np.sin(0.4 * np.arange(N)[:, None] + 0.04 * t + 4.0) * np.cos(0.4 * np.arange(N)[None, :] + 0.04 * t + 4.0)
    depth_gradient = 0.5 + 0.5 / (1 + np.exp((np.arange(N) - 62.5) / 12.5))
    light *= depth_gradient[:, None]
    light *= 0.75 + 0.25 * np.cos(np.linspace(0, 2 * np.pi, N))[None, :]
    light += harmonic_pulse(t) * 0.1

    # Destructive interference field (shading pulse)
    if t % 1600 == 0:
        light[50:75, 50:75] *= 0.5

    light = np.clip(light, 0, 1.2)

    # Apply depth-driven gradients
    light[soil_zone] = 0.0  # No light in soil zone
    oxygen[soil_zone] *= 0.1  # Severely reduce oxygen in soil zone
    organic[soil_zone] += 0.001  # Detritus fall into soil zone

    # Bloom phase logic
    bloom_phase = "growth" if t < 1600 else "peak" if t <= 2800 else "decline"
    organic_injection_factor = 1.5 if bloom_phase == "growth" else 0.7 if bloom_phase == "decline" else 1.0
    ammonia_injection_factor = 1.5 if bloom_phase == "growth" else 0.7 if bloom_phase == "decline" else 1.0

    # Disruptions
    decay_organic_mod = decay_organic
    nitroso_nitrate_boost = 0.015
    co2_replenish_mod = co2_replenish
    if t == 2400:  # NH₃ surge
        pulse = harmonic_pulse(t)
        ammonia[50:75, 50:75] += (0.005 + pulse[50:75, 50:75] * 0.002) * ammonia_injection_factor
    if t == 2480:  # HET collapse
        mask = (bacteria == HET) & (ammonia > 0.01)
        death_chance = np.random.rand(N, N)
        bacteria[mask & (death_chance < 0.5)] = EMPTY
        decay_organic_mod = decay_organic * 0.8
    if 2480 <= t < 2560:
        decay_organic_mod = decay_organic * 0.8
    if t == 2560:  # NO₃ spike
        nitroso_nitrate_boost = 0.01
    if t == 2640:  # pH rebound
        ph[50:75, 50:75] -= 0.3
        co2_replenish_mod = co2_replenish + harmonic_pulse(t).mean() * 0.0005
    if t == 1600:  # DOC peak during peak phase
        organic += 0.005

    # Tier 2 oscillatory contradiction injection
    if 1440 <= t < 1480:  # Artificial O₂ bloom
        pulse = harmonic_pulse(t)
        oxygen[67:82, 67:82] += 0.05 * pulse[67:82, 67:82]
    if 1520 <= t < 1560:  # NO₃ priming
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
        co2[85:90, 85:90] += 0.01

    # Field-level oscillators
    if t % 600 == 0:
        nitrate[25:29, 25:29] *= 0.5
        oxygen[93:97, 93:97] *= 0.5

    # Memory clearing every 2000 steps
    if t % 2000 == 0:
        memory[50:55, 50:55] = 0
        memory[75:80, 75:80] = 0

    # Periodic organic niches for HET with seeding
    if t % 500 == 0 and np.mean(organic) < 0.001:
        organic[20:25, 20:25] += 0.03
        organic[100:105, 100:105] += 0.03
    if t in [500, 1000] and np.mean(organic) < 0.001:  # HET seeding
        bacteria[20:25, 20:25] = HET
        bacteria[100:105, 100:105] = HET
    if t == 500:  # Early ACTINO seeding
        actino_seed_zone = (organic > 0.1) & (dom_refractory > 0.1) & (ph < 6.7) & (bacteria == EMPTY)
        cyano_neighbors = convolve2d((bacteria == CYANO).astype(int), kernel, mode='same', boundary='wrap')
        actino_seed_zone &= (cyano_neighbors < 3)
        bacteria[actino_seed_zone] = ACTINO

    # ALPHA burst during high-NH3 phases (more frequent)
    if t % 800 == 0 and np.mean(ammonia) > 0.0008:
        bacteria[60:65, 60:65] = ALPHA

    # Micronutrient dynamics (Λ_micro)
    micronutrient += dt * (D_micronutrient * laplacian(micronutrient) - nutrient_sink)
    micronutrient += ammonia * 0.001  # Co-vary with NH₃
    if len(contrast_oxygen) > 0 and contrast_oxygen[-1] < 0.002:
        micronutrient += harmonic_pulse(t) * 0.0001  # Boost during low O₂

    # Siderophore dynamics (active scavenging)
    micronutrient += dt * (D_micronutrient * laplacian(siderophore))
    siderophore = np.clip(siderophore, 0, 0.001)
    micronutrient = np.clip(micronutrient, 0, 0.001)

    # Introduce semi-refractory organic pool
    dom_refractory = np.clip(organic * 0.4, 0, 1.0)
    organic -= dom_refractory * 0.2

    # Spatial nitrate pockets with time-locked O₂ suppression
    if 400 <= t < 800:
        nitrate[25:50, 25:50] += 0.001
        oxygen[25:50, 25:50] *= 0.2

    # Diffusion with field-level self-regulation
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

    # Carbon sink to regulate CO₂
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

    # pH dynamics (without damping, handled in apply_tft_logic)
    ph += dt * (
        D_ph * laplacian(ph)
        + 0.10 * (co2 - 0.05)
        - 0.1 * ammonia
        + 0.1 * nitrate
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

    # Nutrient flux from soil zone (NH3, NO2- release from decay)
    ammonia[soil_zone] += 0.0001  # NH3 release from soil decay
    nitrite[soil_zone] += 0.00005  # NO2- release from reduction

    # Contrast-aware feedback loop reinforcement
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

    # Vectorized Biofilm formation (adjusted for deeper cycles)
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

    # Carrying capacity with masked arrays
    new_bacteria = np.copy(bacteria)
    for b_type, limit, death_prob in [
        (CYANO, 800, 0.8),  # Reduced limit to 800
        (ALGAE, 1250, 0.5),
        (HET, 250, 0.98),
        (NITROSO, 312, 0.9),
        (NITOX, 312, 0.9),
        (DENO, 375, 0.5),
        (ACTINO, 156, 0.9),
        (ALPHA, 156, 0.9),
        (CILIAD, 187, 0.9)
    ]:
        if np.sum(bacteria == b_type) > limit:
            mask = (bacteria == b_type)
            death_chance = np.random.rand(N, N)
            new_bacteria[mask & (death_chance < death_prob)] = EMPTY
            total_deaths += (bacteria == b_type) & (new_bacteria == EMPTY)

    # Localized acidification from dying cells
    death_neighbors = convolve2d(total_deaths, kernel, mode='same', boundary='wrap')
    ph = np.where(death_neighbors >= 3, ph - 0.05, ph)

    # Memory burnout for overpopulated HET
    if het_count > 10416:
        het_mask = (bacteria == HET)
        memory[het_mask] += 0.1
        memory = np.clip(memory, 0, 1)

    # ACTINO seeding (start earlier)
    if t > 1000 and t % 1000 == 0 and np.mean(organic) > 0.001:
        actino_seed_zone = (organic > 0.1) & (dom_refractory > 0.1) & (ph < 6.7) & (bacteria == EMPTY)
        cyano_neighbors = convolve2d((bacteria == CYANO).astype(int), kernel, mode='same', boundary='wrap')
        actino_seed_zone &= (cyano_neighbors < 3)
        bacteria[actino_seed_zone] = ACTINO

    # Memory field update
    memory = 0.9 * memory + 0.1 * (bacteria != EMPTY).astype(float)

    # Contrast-aware growth suppression
    contrast_stress = np.mean(contrast_organic[-10:]) if len(contrast_organic) >= 10 else 0
    spread_modifier = np.exp(-10 * contrast_stress)

    # Count dormant neighbors for Challenge 1
    dormant_mask = np.isin(bacteria, [DORMANT_CYANO, DORMANT_ALGAE, DORMANT_DENO]).astype(int)
    dormant_neighbors = convolve2d(dormant_mask, kernel, mode='same', boundary='wrap')

    # Precompute neighbor counts for all bacteria types
    neighbor_counts = convolve2d((bacteria != EMPTY).astype(int), kernel, mode='same', boundary='wrap')
    cyano_algae_neighbors = convolve2d(np.isin(bacteria, [CYANO, ALGAE]).astype(int), kernel, mode='same', boundary='wrap')
    nitrifier_neighbors = convolve2d(np.isin(bacteria, [NITROSO, NITOX]).astype(int), kernel, mode='same', boundary='wrap')
    prey_neighbors = convolve2d(np.isin(bacteria, [CYANO, ALGAE]).astype(int), kernel, mode='same', boundary='wrap')  # For CILIAD

    # Dynamic CYANO allelopathy penalty (for ALGAE only)
    allelopathy_base = np.ones((N, N))
    cyano_crowding = convolve2d((bacteria == CYANO).astype(int), kernel, mode='same', boundary='wrap')
    allelopathy_strength = np.clip((cyano_crowding - 2) / 4.0, 0, 1)  # Scaled crowd stress
    allelopathy_pulse = harmonic_pulse(t)
    allelopathy_penalty = 1 - 0.3 * allelopathy_strength * (light > 0.8) * (allelopathy_pulse > 0)

    # Vectorized Bacterial spread
    empty_cells = (bacteria == EMPTY) & (~inert_mask)  # Exclude inert cells
    new_bacteria = np.copy(bacteria)

    # Spread logic for each bacteria type
    biofilm_bonus = np.where(biofilm == 1, 1.1, 1.0)
    spread_chance_map = np.random.rand(N, N)

    # Resource-based spread penalties for CYANO and ALGAE
    co2_penalty = np.where(co2 < 0.0015, 0.5, 1.0)
    light_penalty = np.where(light < 0.5, 0.5, 1.0)
    biofilm_penalty = np.where(biofilm == 1, 0.9, 1.0)

    # Dormancy contagion penalty
    dormancy_contagion = np.where(dormant_neighbors >= 3, 0.5, 1.0)

    # Competition penalty for CYANO/ALGAE
    cyano_algae_density_penalty = np.where(cyano_algae_neighbors > 3, 0.4, 1.0)

    # Grazing penalty for CYANO (stronger and earlier)
    grazing_penalty = 1.0 if cyano_count < 416 else 0.5

    # Reduce CYANO spread chance early on
    effective_spread_chance_cyano = spread_chance_cyano * (0.5 if t < 400 else 1.0)

    # Metal memory colonization boost for NITROSO and DENO
    metal_memory_boost = np.where(metal_memory > metal_memory_threshold, 1.5, 1.0)

    # CYANO spread (vectorized)
    co2_limitation_penalty = np.where(co2 < (0.08 + 0.01 * harmonic_pulse(t)), 0.5, 1.0)
    cyano_oxygen_boost = np.minimum(oxygen * 20, 2.0)
    effective_spread_cyano = (effective_spread_chance_cyano * (1 - 0.5 * memory) * spread_modifier * co2_penalty * light_penalty * 
                              biofilm_penalty * dormancy_contagion * cyano_algae_density_penalty * 
                              grazing_penalty * co2_limitation_penalty)
    cyano_spread = (empty_cells & (co2 > growth_threshold_cyano) & 
                    (spread_chance_map < effective_spread_cyano * light * cyano_oxygen_boost * biofilm_bonus) & 
                    (~soil_zone))  # Prevent CYANO in soil zone
    if t < 1500:
        cyano_spread &= ~het_actino_safe_zone  # Protect HET/ACTINO zones
    new_bacteria[cyano_spread] = CYANO

    # ALGAE spread
    algae_oxygen_boost = np.minimum(oxygen * 20, 2.0)
    effective_spread_algae = spread_chance_algae * (1 - 0.5 * memory) * spread_modifier * co2_penalty * light_penalty * biofilm_penalty * dormancy_contagion * cyano_algae_density_penalty * allelopathy_penalty
    algae_spread = empty_cells & (co2 > growth_threshold_algae) & (light > 0.6) & (spread_chance_map < effective_spread_algae * light * algae_oxygen_boost * biofilm_bonus) & (~soil_zone)  # Prevent ALGAE in soil zone
    if t < 1500:
        algae_spread &= ~het_actino_safe_zone  # Protect HET/ACTINO zones
    new_bacteria[algae_spread] = ALGAE

    # HET spread (reduced penalty)
    competition_penalty = np.where(cyano_algae_neighbors > 0, 0.95, 1.0)
    effective_spread_het = spread_chance_het * biofilm_bonus * (1 - memory) * spread_modifier * (1 - biofilm) * competition_penalty
    het_spread = empty_cells & (organic > growth_threshold_het) & (spread_chance_map < effective_spread_het) & (memory < 0.5) & (light < 0.7)
    if t < 800:
        het_spread &= ~(cyano_protection | algae_protection)
    new_bacteria[het_spread] = HET
    high_substrate_steps[het_spread] = 0

    # NITROSO spread (with metal memory boost)
    nitroso_spread = empty_cells & (ammonia > growth_threshold_nitroso) & (spread_chance_map < spread_chance * np.minimum(oxygen * 100, 1.0) * (1 - np.abs(light - 0.5)) * 1.5 * biofilm_bonus * (1 - memory) * spread_modifier * metal_memory_boost) & (nitrite < 0.005) & (ammonia < 0.01)
    if t < 800:
        nitroso_spread &= ~(cyano_protection | algae_protection)
    new_bacteria[nitroso_spread] = NITROSO
    high_substrate_steps[nitroso_spread] = 0

    # NITOX spread
    nitox_spread = empty_cells & (nitrite > growth_threshold_nitox) & (oxygen < 0.01) & (spread_chance_map < spread_chance * np.minimum(oxygen * 100, 1.0) * (1 - np.abs(light - 0.5)) * 1.5 * biofilm_bonus * (1 - memory) * spread_modifier) & (nitrite > 0.0002)
    if t < 800:
        nitox_spread &= ~(cyano_protection | algae_protection)
    new_bacteria[nitox_spread] = NITOX
    high_substrate_steps[nitox_spread] = 0

    # DENO spread with facilitation bonus (with metal memory boost)
    deno_spread_bonus = np.where(nitrifier_neighbors >= 2, 1.2, 1.0)
    effective_spread_deno = spread_chance * (1 - memory) * spread_modifier * deno_spread_bonus * metal_memory_boost
    deno_spread = empty_cells & (nitrate > 0.0002) & (oxygen < 0.002) & (spread_chance_map < effective_spread_deno)
    new_bacteria[deno_spread] = DENO
    high_substrate_steps[deno_spread] = 0

    # ACTINO spread (inhibited by cyanobacteria)
    actino_inhibition = 1 - (cyano_count + algae_count) / (N * N * 0.05)
    actino_inhibition = max(0, min(1, actino_inhibition))
    effective_spread_actino = spread_chance_actino * (1 - memory) * spread_modifier * actino_inhibition
    actino_spread = empty_cells & (organic > growth_threshold_actino) & (spread_chance_map < effective_spread_actino)
    new_bacteria[actino_spread] = ACTINO
    high_substrate_steps[actino_spread] = 0

    # ALPHA spread (linked to bloom expansion)
    alpha_modifier = 1 + min((ammonia.mean() + nitrite.mean()) * 600, 4.0) + 0.5 * harmonic_pulse(t)
    alpha_modifier = np.clip(alpha_modifier, 0, 5)
    effective_spread_alpha = spread_chance_alpha * (1 - memory) * spread_modifier * alpha_modifier
    alpha_spread = empty_cells & (organic > growth_threshold_alpha) & (spread_chance_map < effective_spread_alpha)
    new_bacteria[alpha_spread] = ALPHA
    high_substrate_steps[alpha_spread] = 0

    # CILIAD spread
    effective_spread_ciliad = spread_chance_ciliad
    ciliad_spread = (bacteria == EMPTY) & (organic > 0.001) & (spread_chance_map < effective_spread_ciliad)
    new_bacteria[ciliad_spread] = CILIAD

    bacteria = new_bacteria
    bacteria[inert_mask] = EMPTY  # Ensure inert cells remain empty

    # Nitrate release from NITOX/HET crashes
    het_crash = len(contrast_het) > 0 and contrast_het[-1] < 0.001
    nitox_crash = len(contrast_nitox) > 0 and contrast_nitox[-1] < 0.001
    if het_crash or nitox_crash:
        for y in range(N):
            for x in range(N):
                if (het_crash and bacteria[y, x] == HET and new_bacteria[y, x] == EMPTY) or \
                   (nitox_crash and bacteria[y, x] == NITOX and new_bacteria[y, x] == EMPTY):
                    y_start, y_end = max(0, y-2), min(N, y+3)
                    x_start, x_end = max(0, x-2), min(N, x+3)
                    nitrate[y_start:y_end, x_start:x_end] += 0.008

    # Oscillating dormancy with CO₂/O₂ balance
    co2_stress = (len(contrast_co2) > 0 and len(contrast_organic) > 0 and contrast_co2[-1] - contrast_organic[-1] > 0.001)
    co2_plateau = len(contrast_co2) >= 10 and abs(co2.mean() - np.mean([contrast_co2[-i] * (N * N) for i in range(1, 11)])) < 0.001
    oxygen_low = np.mean(oxygen) < 0.0015
    oxygen_rebound = np.mean(oxygen) > 0.0005
    dormancy_oxygen_threshold = 0.0010 if co2_stress and oxygen_low else 0.0010
    reactivation_oxygen_threshold = 0.001 if co2_plateau and oxygen_rebound else 0.0015

    # Update low_oxygen_steps for DENO reactivation
    low_oxygen_steps = np.where(oxygen < 0.002, low_oxygen_steps + 1, 0)

    # Bacterial metabolism and survival
    for y in range(N):
        for x in range(N):
            if inert_mask[y, x]:  # Skip inert cells
                continue
            b = bacteria[y, x]
            # Depth-driven metabolic adjustments
            depth_factor = [1.0, 0.9, 0.8, 0.7][depth_layer[y, x]]  # Enzyme efficiency reduction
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

            # Waste suppression feedback
            if organic[y, x] > 0.5 or ammonia[y, x] > 0.1:
                ph_modifier *= 0.6

            # Penalties for excessive organic levels
            if organic[y, x] > 4.0:
                if b == HET:
                    ph_modifier *= 0.6
                oxygen[y, x] *= 0.9
                co2[y, x] += 0.002

            # Nitrate feedback suppression
            if nitrate[y, x] > 0.0003:
                ph_modifier *= 0.5

            # Enzymatic modifier based on micronutrient availability (specific thresholds)
            enzymatic_modifier = 1.0  # Default
            if b in required_threshold:
                threshold = required_threshold[b]
                if micronutrient[y, x] < threshold:
                    enzymatic_modifier = 0.1  # Severe reduction if below threshold
                else:
                    enzymatic_modifier = min(micronutrient[y, x] * scaling_factor, 1.0) * depth_factor

            # Early dormancy due to contagion or depth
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
                        oxygen[y, x] += 0.10 * light[y, x]
                        if light[y, x] > 0.9:
                            organic[y, x] += 0.010
                            organic_prod += 0.010
                            ammonia[y, x] += 0.0002
                            ammonia_prod += 0.0002
                        organic_prod += sugar_yield_cyano * light[y, x]
                        oxygen_prod += 0.10 * light[y, x]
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
                        oxygen[y, x] += 0.10 * light[y, x]
                        if light[y, x] > 0.9:
                            organic[y, x] += 0.002
                            organic_prod += 0.002
                        organic_prod += sugar_yield_algae * light[y, x] * algae_ammonia_boost
                        oxygen_prod += 0.10 * light[y, x]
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
                if t > 1000 and ammonia[y, x] > 0.015 and np.random.rand() < 0.15:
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
                    # Micronutrient usage
                    micronutrient_usage = 0.000001
                    micronutrient[y, x] = max(0, micronutrient[y, x] - micronutrient_usage)
                    metal_memory[y, x] += micronutrient_usage
                    # Normal respiration
                    organic[y, x] -= respiration_rate
                    oxygen[y, x] -= 0.006
                    co2[y, x] += 0.0005
                    ammonia[y, x] += ammonia_release
                    organic_cons += respiration_rate
                    oxygen_cons += 0.006
                    co2_prod += 0.0005
                    ammonia_prod += ammonia_release
                    het_growth += 1
                elif enzymatic_modifier < 0.2 and organic[y, x] > 0.005:
                    # Fallback partial respiration mode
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
                    # Incomplete respiration due to low micronutrients
                    organic[y, x] -= 0.5 * respiration_rate
                    co2[y, x] += 0.0003
                    organic_cons += 0.5 * respiration_rate
                    co2_prod += 0.0003
            elif b == NITROSO:
                if ph[y, x] < 6.5 or ph[y, x] > 7.8:
                    new_bacteria[y, x] = EMPTY
                    nitroso_death += 1
                    continue
                if nitrate[y, x] > 0.01 and np.random.rand() < 0.3:
                    new_bacteria[y, x] = EMPTY
                    nitroso_death += 1
                    continue
                if ammonia[y, x] > oxidation_rate and oxygen[y, x] > 0.00003 and np.random.rand() < ph_modifier * enzymatic_modifier:
                    # Micronutrient usage
                    micronutrient_usage = 0.000001
                    micronutrient[y, x] = max(0, micronutrient[y, x] - micronutrient_usage)
                    metal_memory[y, x] += micronutrient_usage
                    # Normal nitrification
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
                    # Incomplete nitrification: ammonia not fully processed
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
                if nitrate[y, x] > 0.01 and np.random.rand() < 0.3:
                    new_bacteria[y, x] = EMPTY
                    nitox_death += 1
                    continue
                if nitrite[y, x] > growth_threshold_nitox and oxygen[y, x] > 0.00002 and np.random.rand() < ph_modifier * enzymatic_modifier:
                    # Micronutrient usage
                    micronutrient_usage = 0.000001
                    micronutrient[y, x] = max(0, micronutrient[y, x] - micronutrient_usage)
                    metal_memory[y, x] += micronutrient_usage
                    # Normal nitrification
                    nitrite[y, x] -= 0.002
                    oxygen[y, x] -= 0.002
                    nitrate[y, x] += 0.250  # Increased from 0.200
                    nitrite_cons += 0.002
                    oxygen_cons += 0.002
                    nitrate_prod += 0.250
                    nitox_growth += 1
                elif enzymatic_modifier < 0.2:
                    # Incomplete nitrification: nitrite not fully processed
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
                if oxygen[y, x] > 0.0010 * enzymatic_modifier:
                    new_bacteria[y, x] = DORMANT_DENO
                    dormant_steps[y, x] = 0
                    deno_death += 1
                    continue
                death_prob = 1.0 if nitrifier_neighbors[y, x] < 2 else 0.5
                if nitrate[y, x] > growth_threshold_deno and np.random.rand() < ph_modifier * enzymatic_modifier:
                    # Micronutrient usage
                    micronutrient_usage = 0.000001
                    micronutrient[y, x] = max(0, micronutrient[y, x] - micronutrient_usage)
                    metal_memory[y, x] += micronutrient_usage
                    # Normal denitrification
                    nitrate[y, x] -= 0.001
                    co2[y, x] -= 0.001
                    co2[y, x] = max(0, co2[y, x])
                    oxygen[y, x] += 0.0005
                    nitrate_cons += 0.001
                    oxygen_prod += 0.0005
                    co2_cons += 0.001
                    deno += 1
                elif enzymatic_modifier < 0.2:
                    # Incomplete denitrification: NO₂⁻ buildup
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
                    dormant_steps[y, x] = 0  # Reset dormancy aging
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
                if ph[y, x] < 6.3 or ph[y, x] > 7.8:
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
                if ph[y, x] < 6.4 or ph[y, x] > 7.8:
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
                if prey_neighbors[y, x] >= 2 and np.random.rand() < 0.10:  # Reduced from 0.15
                    # Find nearby prey using a precomputed mask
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
                        ammonia[y, x] += 0.006  # Increased from 0.004
                        nitrate[y, x] += 0.0005  # NO3- release from grazing
                        oxygen[y, x] -= 0.001
                        ciliad_growth += 1

    bacteria = new_bacteria
    bacteria[inert_mask] = EMPTY  # Ensure inert cells remain empty

    # DOM and NO3- release in dead CYANO and ALGAE zones
    if cyano_death > 0:
        death_mask = (bacteria == CYANO) & (new_bacteria == EMPTY)
        organic[death_mask] += 0.002 * cyano_death / (N * N)  # Scale with death count
        nitrate[death_mask] += 0.001 * cyano_death / (N * N)
    if algae_death > 0:
        death_mask = (bacteria == ALGAE) & (new_bacteria == EMPTY)
        organic[death_mask] += 0.002 * algae_death / (N * N)  # Scale with death count
        nitrate[death_mask] += 0.0005 * algae_death / (N * N)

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

    # Apply consolidated TFT logic (less frequently to reduce overhead)
    if t % 10 == 0:
        new_bacteria, organic, organic_prod, ammonia, ammonia_prod, ph, siderophore = apply_tft_logic(
            t, bacteria, new_bacteria, organic, organic_prod, ammonia, ammonia_prod, co2, light, dom_refractory, ph,
            contrast_cyano, contrast_oxygen, contrast_nitrate, siderophore, harmonic_pulse, kernel
        )

    # Log to a list and print to console
    if t % log_interval == 0 or t == timesteps - 1:
        co2_region = co2[57:62, 57:62].mean()
        log_msg = (f'Step {t}: CYANO={np.sum(bacteria == CYANO)}, ALGAE={np.sum(bacteria == ALGAE)}, '
                   f'HET={np.sum(bacteria == HET)}, NITROSO={np.sum(bacteria == NITROSO)}, NITOX={np.sum(bacteria == NITOX)}, DENO={np.sum(bacteria == DENO)}, '
                   f'ACTINO={np.sum(bacteria == ACTINO)}, ALPHA={np.sum(bacteria == ALPHA)}, CILIAD={np.sum(bacteria == CILIAD)}, '
                   f'CO2={co2.mean():.4f}, CO2_region={co2_region:.4f}, Organic={organic.mean():.4f}, '
                   f'Max Organic={np.max(organic):.4f}, NH3={ammonia.mean():.4f}, NO2-={nitrite.mean():.4f}, NO3-={nitrate.mean():.4f}, O2={oxygen.mean():.4f}, pH={ph.mean():.2f}')
        log_messages.append(log_msg)
        print(log_msg)