import numpy as np
from scipy.signal import convolve2d
import matplotlib.pyplot as plt

# Grid and time
N = 125
timesteps = 6000
graph_steps = list(range(0, 6000, 500))
spatial_plot_steps = [500, 1500, 3000, 4500, 5999]
dt = 1.0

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
bacteria[10:12, 10:15] = HET  # Reduced to 10 cells (2x5 patch)
bacteria[24, 24] = NITROSO
bacteria[25, 25] = NITROSO  # Added for 3 NITROSO total
bacteria[26, 26] = NITROSO
bacteria[27, 27] = NITOX
bacteria[28, 28] = NITOX    # Added for 2 NITOX total
bacteria[37, 37] = DENO
bacteria[100, 25] = DENO
bacteria[18, 100] = DENO
bacteria[29, 29] = ACTINO   # Added for 2 ACTINO total
bacteria[30, 30] = ACTINO
bacteria[105, 105] = ALPHA
bacteria[7:12, 7:12] = CILIAD

# Set bacteria in inert areas to EMPTY
bacteria[inert_mask] = EMPTY

# Verify NITROSO and NITOX initial positions
if inert_mask[24, 24]:
    print("Warning: NITROSO initial position [24, 24] is an inert cell. Adjusting position.")
    bacteria[23, 23] = NITROSO
    bacteria[24, 24] = EMPTY
if inert_mask[25, 25]:
    print("Warning: NITROSO initial position [25, 25] is an inert cell. Adjusting position.")
    bacteria[22, 22] = NITROSO
    bacteria[25, 25] = EMPTY
if inert_mask[26, 26]:
    print("Warning: NITROSO initial position [26, 26] is an inert cell. Adjusting position.")
    bacteria[21, 21] = NITROSO
    bacteria[26, 26] = EMPTY
if inert_mask[27, 27]:
    print("Warning: NITOX initial position [27, 27] is an inert cell. Adjusting position.")
    bacteria[20, 20] = NITOX
    bacteria[27, 27] = EMPTY
if inert_mask[28, 28]:
    print("Warning: NITOX initial position [28, 28] is an inert cell. Adjusting position.")
    bacteria[19, 19] = NITOX
    bacteria[28, 28] = EMPTY

# Environment (TFT Contrast Components)
base_nothingness = 0.01
depletion_factor = 0.05
activity_factor = 0.20
nothingness = np.ones((N, N)) * base_nothingness
co2 = np.full((N, N), 0.05)
organic = np.zeros((N, N))
oxygen = np.zeros((N, N))
oxygen[30:42, 30:42] = 0.00005
oxygen[93:105, 18:30] = 0.00005
oxygen[12:24, 93:105] = 0.00005
ammonia = np.zeros((N, N))
ammonia[24:28, 24:28] = 0.003
nitrite = np.zeros((N, N))
nitrate = np.zeros((N, N))
nitrate[37:41, 37:41] = 0.002
nitrate[100:104, 25:29] = 0.002
nitrate[18:22, 100:104] = 0.002
ph = np.full((N, N), 7.0)
dormant_steps = np.zeros((N, N), dtype=int)
high_substrate_steps = np.zeros((N, N), dtype=int)
biofilm = np.zeros((N, N), dtype=int)
contrast_field = np.zeros((N, N))
memory_field = np.zeros((N, N))
low_oxygen_steps = np.zeros((N, N), dtype=int)
phosphate = np.full((N, N), 0.0005)
D_phosphate = 0.01
phosphate_uptake_rate = 0.00001

# Add Consciousness field
consciousness_field = np.zeros((N, N))
CONSCIOUSNESS_BASE = 0.1
CONSCIOUSNESS_RESPONSE = 0.05
ENTROPY_THRESHOLD = 0.001
SPIRAL_FACTOR = 0.1

# Temperature field (in °F) - Fixed within 10°F range, no variation
temperature = np.zeros((N, N))
temperature_base = {
    0: 75.0,  # Surface layer
    1: 71.7,  # Mid-depth (1/3 of 10°F drop)
    2: 68.3,  # Deeper (2/3 of 10°F drop)
    3: 65.0   # Bottom
}

# Wavelengths for frequency absorption (nm)
wavelengths = {
    0: 400,  # Violet (surface)
    1: 550,  # Green (mid-depth)
    2: 700,  # Red (deep)
    3: 800   # Infrared (soil zone, minimal absorption)
}

# Water memory field (harmonic gradient influenced by light frequencies)
water_memory_field = np.zeros((N, N))
WATER_MEMORY_DECAY = 0.01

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
    DENO: 0.000005,
}
scaling_factor = 2000

# Boost initial CO₂
co2[57:62, 57:62] += 0.01
co2[85:90, 85:90] += 0.03

# TFT harmonic pulses setup
fibonacci = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233]
f_n = np.array(fibonacci) / np.sum(fibonacci)
A_0 = 0.5
T = 200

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

# Parameters
photo_rate = 0.003
sugar_yield_cyano = 0.3
sugar_yield_algae = 0.4
dom_lability_cyano = 0.9
dom_lability_algae = 0.4
respiration_rate = 0.005
ammonia_release = 0.06
oxidation_rate = 0.001
growth_threshold_cyano = 0.0005
growth_threshold_algae = 0.0005
growth_threshold_het = 0.0005  # Lowered to support HET spread
growth_threshold_nitroso = 0.0002
growth_threshold_nitox = 0.0002
growth_threshold_deno = 0.00008
growth_threshold_actino = 0.0003
growth_threshold_alpha = 0.0003
spread_chance_cyano = 6.0  # Increased to boost CYANO spread
spread_chance_algae = 7.0  # Increased to boost ALGAE spread
spread_chance = 0.1
spread_chance_deno = 0.060
spread_chance_het = 0.05
spread_chance_actino = 0.00005
spread_chance_alpha = 0.00005
spread_chance_ciliad = 0.00002
b_cyano = 0.05
b_algae = 0.05
b_het = 0.3
b_nitroso = 0.05
b_nitox = 0.05
b_deno = 0.1
b_actino = 0.05
b_alpha = 0.05
k_contrast = 2.0
survival_threshold_cyano = 0.0005
survival_threshold_algae = 0.0005
survival_threshold_het = 0.0002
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
D_nitrate = 0.00002
D_ph = 0.0005
decay_organic = 0.0025
decay_ammonia = 0.000005
decay_oxygen = 0.00001
decay_nitrite = 0.000005
decay_nitrate = 0.0000005
co2_replenish = 0.080
oxygen_trickle = 0.00002
het_threshold = 0.002
nitroso_threshold = 0.001
nitox_threshold = 0.001
deno_threshold = 0.001
organic_carrying_capacity = 0.01
ammonia_carrying_capacity = 0.001
nitrite_carrying_capacity = 0.0005
nitrate_carrying_capacity = 0.002
max_dormant_steps = 50
max_high_substrate_steps = 20
efficiency_cap = 0.7
nutrient_sink = 0.000005
contrast_threshold = 0.005
dormancy_oxygen_threshold = 0.0001
reactivation_oxygen_threshold = 0.001
ciliad_carrying_capacity = 20
oxygen_consumption_rate = 0.0008

# Quorum sensing thresholds
quorum_threshold_cyano = 3  # Lowered to support CYANO spread
quorum_threshold_algae = 3  # Lowered to support ALGAE spread
quorum_threshold_het = 2    # Reverted to original
quorum_threshold_nitroso = 2
quorum_threshold_nitox = 2
quorum_threshold_deno = 2
quorum_threshold_actino = 2
quorum_threshold_alpha = 2
quorum_threshold_ciliad = 2

# Seed organic patches
organic[12:16, 12:16] = 0.030
organic[55:59, 55:59] = 0.030
organic[87:91, 87:91] = 0.030

# Seed initial detritus and CO2 spike in HET refuge zone
organic[15:25, 15:25] += 0.01
co2[15:25, 15:25] += 0.005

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
het_safe_zone = np.zeros((N, N), dtype=bool)
het_safe_zone[15:25, 15:25] = True

# Modified Laplacian for spiral diffusion
def spiral_laplacian(field, spiral_factor=SPIRAL_FACTOR):
    lap = (
        -4 * field +
        np.roll(field, 1, axis=0) + np.roll(field, -1, axis=0) +
        np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1)
    )
    spiral = spiral_factor * (
        np.roll(field, (1, 1), axis=(0, 1)) +
        np.roll(field, (-1, -1), axis=(0, 1)) -
        np.roll(field, (1, -1), axis=(0, 1)) -
        np.roll(field, (-1, 1), axis=(0, 1))
    )
    return lap + spiral

# Vectorized temperature-dependent growth modifier
def temp_growth_modifier(temp, microbe_type):
    modifier = np.ones_like(temp)
    
    if microbe_type in [CYANO, ALGAE]:
        modifier = np.where((temp >= 77) & (temp <= 86), 1.0, modifier)
        modifier = np.where(temp < 77, 0.5 + 0.5 * (temp - 59) / 18, modifier)
        modifier = np.where(temp > 86, 1.0 - 0.5 * (temp - 86) / 18, modifier)
    elif microbe_type in [HET, NITROSO, NITOX]:
        modifier = np.where((temp >= 68) & (temp <= 77), 1.0, modifier)
        modifier = np.where(temp < 68, 0.5 + 0.5 * (temp - 50) / 18, modifier)
        modifier = np.where(temp > 77, 1.0 - 0.5 * (temp - 77) / 9, modifier)
    elif microbe_type == DENO:
        modifier = np.where((temp >= 59) & (temp <= 68), 1.0, modifier)
        modifier = np.where(temp < 59, 0.5 + 0.5 * (temp - 41) / 18, modifier)
        modifier = np.where(temp > 68, 1.0 - 0.5 * (temp - 68) / 18, modifier)
    elif microbe_type == CILIAD:
        modifier = np.where((temp >= 59) & (temp <= 86), 1.0, modifier)
        modifier = np.where(temp < 59, 0.5 + 0.5 * (temp - 50) / 9, modifier)
        modifier = np.where(temp > 86, 1.0 - 0.5 * (temp - 86) / 18, modifier)
    
    return np.clip(modifier, 0.5, 1.0)

# Updated TFT Logic Function with Consciousness, Temperature, and Water Memory
def apply_tft_logic(t, bacteria, organic, organic_prod, ammonia, ammonia_prod, co2, light, dom_refractory, ph, contrast_field, contrast_oxygen, contrast_nitrate, siderophore, harmonic_pulse, kernel, bloom_phase, consciousness_field, temperature, water_memory_field):
    new_bacteria = bacteria.copy()
    gradient_field = np.gradient(harmonic_pulse(t))
    gradient_intensity = np.sqrt(gradient_field[0]**2 + gradient_field[1]**2)
    
    # Update Consciousness field based on environmental gradients and memory
    nutrient_grad = np.sqrt(np.gradient(organic)[0]**2 + np.gradient(organic)[1]**2)
    consciousness_field += CONSCIOUSNESS_RESPONSE * (nutrient_grad + memory_field)
    consciousness_field = np.clip(consciousness_field, 0, 1.0)
    
    # Entropy limit: Reduce Consciousness response if gradients are too small/big
    entropy_mask = (nutrient_grad < ENTROPY_THRESHOLD) | (nutrient_grad > 1/ENTROPY_THRESHOLD)
    consciousness_field[entropy_mask] *= 0.5
    
    # Use Consciousness to modulate bacterial behavior
    cyano_stress = (gradient_intensity > 0.4) & (consciousness_field < 0.2)
    cyano_density = convolve2d((bacteria == CYANO).astype(int), kernel, mode='same', boundary='wrap')
    cyano_density_stress = cyano_density > 5
    if np.any(cyano_stress & cyano_density_stress):
        death_chance = np.random.rand(N, N)
        new_bacteria[(bacteria == CYANO) & (death_chance < 0.4) & cyano_stress & cyano_density_stress] = EMPTY

    # Increase organic leakage during blooms, modulated by Consciousness
    organic_leakage_mask = (light > 0.9) & (co2 > 0.08) & (consciousness_field > 0.3)
    organic[organic_leakage_mask] += 0.0005 * consciousness_field[organic_leakage_mask]
    if bloom_phase == "peak":
        organic[organic_leakage_mask] += 0.002 * consciousness_field[organic_leakage_mask]  # Increased to enhance bloom
    organic_prod += np.sum(organic_leakage_mask) * 0.0005

    ammonia_pulse = 0.006 + 0.0003 * harmonic_pulse(t)
    ammonia_pulse_mask = (bacteria == CYANO) & (light > 0.6) & (co2 > 0.05)
    ammonia[ammonia_pulse_mask] += ammonia_pulse[ammonia_pulse_mask]
    ammonia_prod += np.sum(ammonia_pulse[ammonia_pulse_mask])

    # Ammonia production by HET
    het_ammonia_production = (bacteria == HET) * 0.001
    ammonia += het_ammonia_production
    ammonia_prod += np.sum(het_ammonia_production)

    if len(contrast_oxygen) >= 10:
        decay_rate = np.mean(np.diff(contrast_oxygen[-10:]))
        if decay_rate < 0:
            organic += dom_refractory * 0.1

    pH_phase = harmonic_pulse(t) * (light > 0.6) * (organic > 0.0001)
    ph += 0.01 * pH_phase * np.exp(-np.abs(ph - 7.0))

    ph_stress = np.abs(ph - 7.0) > 0.25
    death_chance = np.random.rand(N, N)
    death_chance += np.where(ph > 7.3, 0.1, 0) + np.where(ph < 6.7, 0.1, 0)
    new_bacteria[ph_stress & (death_chance < 0.05) & (bacteria != EMPTY)] = EMPTY
    new_bacteria[(bacteria == CYANO) & (death_chance < 0.1) & ((ph > 7.3) | (ph < 6.7))] = EMPTY

    if len(contrast_oxygen) > 0 and len(contrast_nitrate) > 0:
        Λ_micro = harmonic_pulse(t)
        siderophore += Λ_micro * (
            (contrast_oxygen[-1] < 0.002) * 0.0001 +
            (contrast_nitrate[-1] < 0.0001) * 0.00005
        )

    return new_bacteria, organic, organic_prod, ammonia, ammonia_prod, ph, siderophore, consciousness_field, temperature, water_memory_field

# Main simulation loop
bloom_ready_avg = 0.0
try:
    for t in range(timesteps):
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

        cyano_count = np.sum(bacteria == CYANO)
        algae_count = np.sum(bacteria == ALGAE)
        het_count = np.sum(bacteria == HET)
        nitroso_count = np.sum(bacteria == NITROSO)
        nitox_count = np.sum(bacteria == NITOX)
        deno_count = np.sum(bacteria == DENO)
        actino_count = np.sum(bacteria == ACTINO)
        alpha_count = np.sum(bacteria == ALPHA)
        ciliad_count = np.sum(bacteria == CILIAD)

        # Update light and temperature
        light = 0.8 + 0.3 * np.sin(0.4 * np.arange(N)[:, None] + 0.04 * t + 4.0) * np.cos(0.4 * np.arange(N)[None, :] + 0.04 * t + 4.0)
        depth_gradient = 0.5 + 0.5 / (1 + np.exp((np.arange(N) - 62.5) / 12.5))
        light *= depth_gradient[:, None]
        light *= 0.75 + 0.25 * np.cos(np.linspace(0, 2 * np.pi, N))[None, :]
        light += harmonic_pulse(t) * 0.2
        light[depth_layer == 1] *= 0.7
        light[depth_layer == 2] *= 0.4
        light[depth_layer == 3] = 0.0
        light = np.clip(light, 0, 1.5)

        # Update temperature based on depth (fixed values, no variation)
        for layer in range(4):
            base_temp = temperature_base[layer]
            temperature[depth_layer == layer] = base_temp
        temperature = np.clip(temperature, 41, 104)

        # Update water memory field (harmonic gradient from light frequencies)
        freq_field = np.zeros((N, N))
        for layer in range(4):
            freq = 3e8 / (wavelengths[layer] * 1e-9)
            freq_norm = (freq - 3e8 / (800 * 1e-9)) / (3e8 / (400 * 1e-9) - 3e8 / (800 * 1e-9))
            freq_field[depth_layer == layer] = freq_norm
        water_memory_field += 0.1 * freq_field * light * harmonic_pulse(t)
        water_memory_field -= WATER_MEMORY_DECAY * water_memory_field
        water_memory_field = np.clip(water_memory_field, 0, 1.0)

        oxygen[soil_zone] *= 0.01
        organic[soil_zone] += 0.001

        if np.mean(co2) > 0.1 and np.mean(ammonia) > 0.04:
            bloom_phase = "peak"
        elif np.mean(oxygen) < 0.002:
            bloom_phase = "decline"
        else:
            bloom_phase = "growth"

        organic_injection_factor = 1.5 if bloom_phase == "growth" else 0.7 if bloom_phase == "decline" else 1.0
        ammonia_injection_factor = 1.5 if bloom_phase == "growth" else 0.7 if bloom_phase == "decline" else 1.0

        if len(contrast_oxygen) >= 5 and np.mean(contrast_oxygen[-5:]) > 0.05 and np.mean(biofilm) > 0.03:
            oxygen *= 0.8

        micronutrient += dt * (spiral_laplacian(micronutrient) - nutrient_sink)
        micronutrient += ammonia * 0.001
        if len(contrast_oxygen) > 0 and contrast_oxygen[-1] < 0.002:
            micronutrient += harmonic_pulse(t) * 0.0001

        micronutrient += dt * (D_micronutrient * spiral_laplacian(siderophore))
        siderophore = np.clip(siderophore, 0, 0.001)
        micronutrient = np.clip(micronutrient, 0, 0.001)

        dom_refractory = np.clip(organic * 0.5, 0, 1.0)
        organic -= dom_refractory * 0.15
        dom_refractory[15:25, 15:25] *= 0.1

        organic[~soil_zone] += 0.0005

        organic_stress = np.mean(contrast_organic[-10:]) if len(contrast_organic) >= 10 else 0
        ammonia_stress = np.mean(contrast_ammonia[-10:]) if len(contrast_ammonia) >= 10 else 0
        nitrite_stress = np.mean(contrast_nitrite[-10:]) if len(contrast_nitrite) >= 10 else 0
        nitrate_stress = np.mean(contrast_nitrate[-10:]) if len(contrast_nitrate) >= 10 else 0
        oxygen_stress = np.mean(contrast_oxygen[-10:]) if len(contrast_oxygen) >= 10 else 0

        organic_decay_factor = decay_organic * (1 + 2 * max(0, organic_stress - contrast_threshold))
        ammonia_decay_factor = decay_ammonia * (1 + 2 * max(0, ammonia_stress - contrast_threshold))
        nitrite_decay_factor = decay_nitrite * (1 + 2 * max(0, nitrite_stress - contrast_threshold))
        nitrate_decay_factor = decay_nitrate * (1 + 2 * max(0, nitrate_stress - contrast_threshold))
        oxygen_decay_factor = decay_oxygen * (1 + 2 * max(0, oxygen_stress - contrast_threshold))

        D_oxygen_eff = D_oxygen * (1 - 0.2 * biofilm)
        D_nitrate_eff = D_nitrate

        carbon_sink = np.maximum(0, co2 - 0.1) * 0.01
        co2 -= carbon_sink

        co2 += dt * (D_co2 * spiral_laplacian(co2) + co2_replenish - nutrient_sink)
        organic += dt * (D_organic * (1 - 0.2 * biofilm) * spiral_laplacian(organic) - organic_decay_factor * organic - nutrient_sink)
        ammonia += dt * (D_ammonia * (1 - 0.2 * biofilm) * spiral_laplacian(ammonia) - ammonia_decay_factor * ammonia - nutrient_sink)
        nitrite += dt * (D_nitrite * (1 - 0.2 * biofilm) * spiral_laplacian(nitrite) - nitrite_decay_factor * nitrite - nutrient_sink)
        nitrate += dt * (D_nitrate_eff * spiral_laplacian(nitrate) - nitrate_decay_factor * nitrate - nutrient_sink)
        phosphate += dt * (D_phosphate * spiral_laplacian(phosphate) - nutrient_sink)
        oxygen += dt * (D_oxygen_eff * spiral_laplacian(oxygen) - oxygen_decay_factor * oxygen + oxygen_trickle - nutrient_sink)
        micronutrient += dt * (D_micronutrient * spiral_laplacian(micronutrient) - nutrient_sink)

        phosphate[soil_zone] += 0.00002
        phosphate = np.clip(phosphate, 0, 0.005)

        non_photosynthetic_count = het_count + nitroso_count + nitox_count + deno_count + actino_count + alpha_count
        oxygen -= dt * (oxygen_consumption_rate * non_photosynthetic_count / (N * N))
        oxygen = np.clip(oxygen, 0, 0.05)

        ph += dt * (
            D_ph * spiral_laplacian(ph)
            + 0.02 * (co2 - 0.05)
            - 0.09 * ammonia
            + 0.08 * nitrate
            + 0.015 * organic
            - 0.22 * (ph - 7.0)
            + 0.05 * np.sin(t / 200.0)
            + 0.02 * np.sin(t / 50.0) * (nitrate > 0.002)
        )
        ph_swing = np.abs(ph - np.mean(ph))
        ph_damp = np.where(ph_swing > 0.3, -0.05 * ph_swing, 0)
        ph += ph_damp

        if bloom_phase == "decline":
            ph -= 0.05
        ph = np.clip(ph, 6.7, 7.3)

        co2 = np.clip(co2, 0, None)
        organic = np.clip(organic, 0, 5)
        ammonia = np.clip(ammonia, 0, 5)
        nitrite = np.clip(nitrite, 0, 5)

        ammonia[soil_zone] += 0.000002
        nitrite[soil_zone] += 0.00005
        nitrate[soil_zone] += 0.0001

        if len(contrast_oxygen) > 0 and contrast_oxygen[-1] < 0.002:
            co2_replenish *= 0.5
            decay_organic *= 0.5

        oxygen = np.where((biofilm == 1) & (oxygen > 0.0008), oxygen * 0.9, oxygen)

        new_biofilm = np.zeros_like(biofilm)
        for b_type in [CYANO, HET, NITROSO, DENO, NITOX, ALGAE, ACTINO, ALPHA, CILIAD]:
            mask = (bacteria == b_type).astype(int)
            neighbor_count = convolve2d(mask, kernel, mode='same', boundary='wrap')
            new_biofilm = np.where(mask & (neighbor_count >= 3), 1, new_biofilm)
        total_biofilm = np.sum(new_biofilm)
        if total_biofilm > 0.10 * N * N:
            death_chance = np.random.rand(N, N)
            new_biofilm = np.where(new_biofilm & (death_chance < 0.05), 0, new_biofilm)
        if len(contrast_cyano) >= 5 and np.mean(contrast_cyano[-5:]) < 0.001:
            new_biofilm[new_biofilm == 1] = np.random.choice([0, 1], size=new_biofilm.shape, p=[0.2, 0.8])[new_biofilm == 1]
        biofilm = new_biofilm

        resources = 0.4 * co2 + 0.3 * organic + 0.2 * oxygen
        pop_density = (bacteria != EMPTY).astype(float)
        nothingness = base_nothingness + depletion_factor * (1 - resources) + activity_factor * (1 - pop_density)
        
        cyano_density_term = np.where(bacteria == CYANO, 1 if cyano_count < 2000 else 1 - (cyano_count - 2000) / 2000, 1)
        algae_density_term = np.where(bacteria == ALGAE, 1 if algae_count < 1100 else 1 - (algae_count - 1100) / 1100, 1)
        
        competition = -0.2 * (convolve2d((bacteria == CYANO).astype(int), kernel, mode='same', boundary='wrap') * (bacteria == ALGAE).astype(float) +
                             convolve2d((bacteria == ALGAE).astype(int), kernel, mode='same', boundary='wrap') * (bacteria == CYANO).astype(float) +
                             convolve2d((bacteria == ALPHA).astype(int), kernel, mode='same', boundary='wrap') * (np.isin(bacteria, [CYANO, ALGAE]).astype(float)) +
                             convolve2d((bacteria == NITOX).astype(int), kernel, mode='same', boundary='wrap') * (np.isin(bacteria, [CYANO, ALGAE]).astype(float)) +
                             convolve2d((bacteria == HET).astype(int), kernel, mode='same', boundary='wrap') * (np.isin(bacteria, [CYANO, ALGAE]).astype(float)))
        predation = 0.02 * convolve2d((bacteria == CILIAD).astype(int), kernel, mode='same', boundary='wrap') * (np.isin(bacteria, [CYANO, ALGAE]).astype(float))
        resource_penalty = -0.2 * (1 - resources) * (np.isin(bacteria, [ALPHA, NITOX]).astype(float))
        growth_bonus = 1.5 * resources * (bacteria == ALGAE).astype(float) * algae_density_term * (1 + 0.2 * np.sin(t / 200)) + \
                       1.5 * resources * (bacteria == CYANO).astype(float) * cyano_density_term * (1 + 0.2 * np.sin(t / 200))
        interaction_term = competition + predation + resource_penalty + growth_bonus
        somethingness = 0.4 * co2 + 0.3 * organic + 0.2 * oxygen + 0.2 * pop_density + 0.1 * interaction_term
        
        distance_from_target = np.zeros((N, N))
        distance_from_target[bacteria == CYANO] = np.abs(cyano_count - 2000) / 2000
        distance_from_target[bacteria == ALGAE] = np.abs(algae_count - 1100) / 1100
        
        contrast_field = np.abs(somethingness - nothingness) * (1 + pop_density + resources * (1 + 5 * distance_from_target))
        pop_change = (cyano_growth + algae_growth + het_growth + nitroso_growth + nitox_growth + deno + actino_growth + alpha_growth + ciliad_growth) / (N * N)
        decay_rate = 0.01 * (1 + np.mean(oxygen) * 10 - np.mean(co2) * 5)
        decay_rate += 0.01 * np.sin(t / 100.0)
        decay_rate = np.clip(decay_rate, 0.005, 0.05)
        memory_field += 0.1 * contrast_field * (pop_change + 0.05)
        memory_field -= decay_rate * memory_field
        memory_field = np.clip(memory_field, 0, 0.9)

        recursive_potential = memory_field
        awareness_field = recursive_potential * contrast_field
        bloom_threshold = 0.005 + 0.002 * (1 - np.mean(co2) / 0.1)
        memory_saturation = np.mean(memory_field) > 0.3
        bloom_ready_avg = 0.5 * bloom_ready_avg + 0.5 * np.mean(awareness_field)
        bloom_trigger = (bloom_ready_avg > bloom_threshold) and not memory_saturation

        stress_factor = 1.0
        if len(contrast_oxygen) >= 5:
            stress_factor = max(0.5, 1 - np.mean(contrast_oxygen[-5:]) + harmonic_pulse(t).mean())
        cyano_limit = int(2200 * stress_factor)
        algae_limit = int(1200 * stress_factor)
        het_limit = int(100 * stress_factor)
        nitroso_limit = int(312 * stress_factor)
        nitox_limit = int(312 * stress_factor)
        deno_limit = int(450 * stress_factor)
        actino_limit = int(30 * stress_factor)
        alpha_limit = int(50 * stress_factor)
        ciliad_limit = int(20 * stress_factor)

        spread_limits = {
            CYANO: float('inf'),
            ALGAE: float('inf'),
            HET: int(max(29, het_limit - het_count)),
            NITROSO: int(max(1, nitroso_limit - nitroso_count)),
            NITOX: int(max(1, nitox_limit - nitox_count)),
            DENO: int(max(1, deno_limit - deno_count)),
            ACTINO: int(max(1, actino_limit - actino_count)),
            ALPHA: int(max(1, alpha_limit - alpha_count)),
            CILIAD: int(max(22, ciliad_limit - ciliad_count))
        }

        dormant_mask = np.isin(bacteria, [DORMANT_CYANO, DORMANT_ALGAE, DORMANT_DENO]).astype(int)
        dormant_neighbors = convolve2d(dormant_mask, kernel, mode='same', boundary='wrap')
        neighbor_counts = convolve2d((bacteria != EMPTY).astype(int), kernel, mode='same', boundary='wrap')
        cyano_algae_neighbors = convolve2d(np.isin(bacteria, [CYANO, ALGAE]).astype(int), kernel, mode='same', boundary='wrap')
        nitrifier_neighbors = convolve2d(np.isin(bacteria, [NITROSO, NITOX]).astype(int), kernel, mode='same', boundary='wrap')
        prey_neighbors = convolve2d(np.isin(bacteria, [CYANO, ALGAE]).astype(int), kernel, mode='same', boundary='wrap')
        het_neighbors = convolve2d((bacteria == HET).astype(int), kernel, mode='same', boundary='wrap')
        ciliad_density = convolve2d((bacteria == CILIAD).astype(int), kernel, mode='same', boundary='wrap')
        nitroso_density = convolve2d((bacteria == NITROSO).astype(int), kernel, mode='same', boundary='wrap')
        nitox_density = convolve2d((bacteria == NITOX).astype(int), kernel, mode='same', boundary='wrap')
        deno_density = convolve2d((bacteria == DENO).astype(int), kernel, mode='same', boundary='wrap')
        actino_density = convolve2d((bacteria == ACTINO).astype(int), kernel, mode='same', boundary='wrap')
        alpha_density = convolve2d((bacteria == ALPHA).astype(int), kernel, mode='same', boundary='wrap')

        quorum_field = np.zeros((N, N))
        cyano_density = convolve2d((bacteria == CYANO).astype(int), kernel, mode='same', boundary='wrap')
        algae_density = convolve2d((bacteria == ALGAE).astype(int), kernel, mode='same', boundary='wrap')
        het_density = convolve2d((bacteria == HET).astype(int), kernel, mode='same', boundary='wrap')
        nitroso_density = convolve2d((bacteria == NITROSO).astype(int), kernel, mode='same', boundary='wrap')
        nitox_density = convolve2d((bacteria == NITOX).astype(int), kernel, mode='same', boundary='wrap')
        deno_density = convolve2d((bacteria == DENO).astype(int), kernel, mode='same', boundary='wrap')
        actino_density = convolve2d((bacteria == ACTINO).astype(int), kernel, mode='same', boundary='wrap')
        alpha_density = convolve2d((bacteria == ALPHA).astype(int), kernel, mode='same', boundary='wrap')
        ciliad_density = convolve2d((bacteria == CILIAD).astype(int), kernel, mode='same', boundary='wrap')

        quorum_field = np.where(bacteria == CYANO, cyano_density, quorum_field)
        quorum_field = np.where(bacteria == ALGAE, algae_density, quorum_field)
        quorum_field = np.where(bacteria == HET, het_density, quorum_field)
        quorum_field = np.where(bacteria == NITROSO, nitroso_density, quorum_field)
        quorum_field = np.where(bacteria == NITOX, nitox_density, quorum_field)
        quorum_field = np.where(bacteria == DENO, deno_density, quorum_field)
        quorum_field = np.where(bacteria == ACTINO, actino_density, quorum_field)
        quorum_field = np.where(bacteria == ALPHA, alpha_density, quorum_field)
        quorum_field = np.where(bacteria == CILIAD, ciliad_density, quorum_field)

        contrast_stress = np.mean(contrast_organic[-10:]) if len(contrast_organic) >= 10 else 0
        spread_modifier = np.exp(-10 * contrast_stress) * (1 + harmonic_pulse(t))

        allelopathy_base = np.ones((N, N))
        cyano_crowding = convolve2d((bacteria == CYANO).astype(int), kernel, mode='same', boundary='wrap')
        allelopathy_strength = np.clip((cyano_crowding - 2) / 4.0, 0, 1)
        allelopathy_pulse = harmonic_pulse(t)
        allelopathy_penalty = 1 - 0.7 * allelopathy_strength * (light > 0.8) * (allelopathy_pulse > 0)
        allelopathy_penalty_algae = 1 - 0.01 * allelopathy_strength * (light > 0.8) * (allelopathy_pulse > 0)

        empty_cells = (bacteria == EMPTY) & (~inert_mask)
        new_bacteria = np.copy(bacteria)

        biofilm_bonus = np.where(biofilm == 1, 1.1, 1.0)
        spread_chance_map = np.random.rand(N, N)

        co2_penalty = np.where(co2 < 0.03, 0.7, np.where(co2 < 0.05, 0.9, 1.0))
        oxygen_stress_penalty = np.where(oxygen > 0.03, 0.8, 1.0)
        light_penalty = 1.0
        light_boost = np.clip(light, 1.0, 1.5)
        dormancy_contagion = np.where(dormant_neighbors >= 3, 0.5, 1.0)
        cyano_algae_density_penalty = 1.0
        grazing_penalty = 1.0 if cyano_count < 300 else 0.5
        metal_memory_boost = np.where(metal_memory > metal_memory_threshold, 1.5, 1.0)

        co2_limitation_penalty = np.where(co2 < (0.05 + 0.01 * harmonic_pulse(t)), 0.99, 1.0)
        cyano_oxygen_boost = np.minimum(oxygen * 20, 2.0)
        contrast_gradient = np.gradient(contrast_field)
        contrast_force = np.sqrt(contrast_gradient[0]**2 + contrast_gradient[1]**2)
        effective_spread_cyano = spread_chance_cyano * spread_modifier * co2_penalty * light_penalty * biofilm_bonus * dormancy_contagion * cyano_algae_density_penalty * allelopathy_penalty * grazing_penalty * co2_limitation_penalty * contrast_force * oxygen_stress_penalty * light_boost
        if bloom_trigger:
            cyano_spread = empty_cells & \
                           (co2 > growth_threshold_cyano * (1 + harmonic_pulse(t))) & \
                           (phosphate > 0.00002) & \
                           (spread_chance_map < effective_spread_cyano * light * cyano_oxygen_boost * temp_growth_modifier(temperature, CYANO) * (1 + 2 * water_memory_field)) & \
                           (quorum_field >= quorum_threshold_cyano) & \
                           (~soil_zone)
        else:
            cyano_spread = np.zeros_like(empty_cells, dtype=bool)
        cyano_spread &= ~het_actino_safe_zone
        cyano_spread &= ~alpha_safe_zone
        cyano_spread_cells = np.where(cyano_spread)
        new_bacteria[cyano_spread] = CYANO
        cyano_growth = np.sum(new_bacteria == CYANO) - cyano_count

        cyano_density = convolve2d((bacteria == CYANO).astype(int), kernel, mode='same', boundary='wrap')
        death_chance = np.random.rand(N, N)
        new_bacteria[(bacteria == CYANO) & (cyano_density > 6) & (death_chance < 0.15)] = EMPTY  # Increased threshold, reduced death chance

        algae_oxygen_boost = np.minimum(oxygen * 20, 2.0)
        effective_spread_algae = spread_chance_algae * spread_modifier * co2_penalty * light_penalty * biofilm_bonus * dormancy_contagion * cyano_algae_density_penalty * allelopathy_penalty_algae * contrast_force * oxygen_stress_penalty
        if bloom_trigger:
            algae_spread = empty_cells & \
                           (co2 > growth_threshold_algae * (1 + harmonic_pulse(t))) & \
                           (phosphate > 0.00002) & \
                           (light > 0.6) & \
                           (spread_chance_map < effective_spread_algae * light * algae_oxygen_boost * temp_growth_modifier(temperature, ALGAE) * (1 + 2 * water_memory_field)) & \
                           (quorum_field >= quorum_threshold_algae) & \
                           (~soil_zone)
        else:
            algae_spread = np.zeros_like(empty_cells, dtype=bool)
        algae_spread &= ~het_actino_safe_zone
        algae_spread &= ~alpha_safe_zone
        algae_spread_cells = np.where(algae_spread)
        new_bacteria[algae_spread] = ALGAE
        algae_growth = np.sum(new_bacteria == ALGAE) - algae_count

        cyano_phosphate_uptake = (new_bacteria == CYANO) * phosphate_uptake_rate
        algae_phosphate_uptake = (new_bacteria == ALGAE) * phosphate_uptake_rate
        het_phosphate_uptake = (new_bacteria == HET) * phosphate_uptake_rate
        nitroso_phosphate_uptake = (new_bacteria == NITROSO) * phosphate_uptake_rate
        nitox_phosphate_uptake = (new_bacteria == NITOX) * phosphate_uptake_rate
        actino_phosphate_uptake = (new_bacteria == ACTINO) * phosphate_uptake_rate
        phosphate -= (cyano_phosphate_uptake + algae_phosphate_uptake + het_phosphate_uptake +
                      nitroso_phosphate_uptake + nitox_phosphate_uptake + actino_phosphate_uptake)
        phosphate = np.clip(phosphate, 0, None)

        if cyano_growth > 0:
            co2 -= 0.0006 * cyano_growth / (N * N)
            organic -= 0.0003 * cyano_growth / (N * N)
            oxygen += 0.0006 * cyano_growth / (N * N)
        if algae_growth > 0:
            co2 -= 0.0006 * algae_growth / (N * N)
            organic -= 0.0003 * algae_growth / (N * N)
            oxygen += 0.0006 * algae_growth / (N * N)

        competition_penalty = np.where(cyano_algae_neighbors > 1, 0.9, 1.0)
        het_crowding_penalty = np.where(het_neighbors > 4, 0.005, 1.0)
        effective_spread_het = spread_chance_het * biofilm_bonus * spread_modifier * (1 - biofilm) * competition_penalty * het_crowding_penalty  # Removed (1 - memory_field)
        het_spread = empty_cells & \
                     (organic > growth_threshold_het * (1 + harmonic_pulse(t))) & \
                     (spread_chance_map < effective_spread_het * temp_growth_modifier(temperature, HET) * (1 + 2 * water_memory_field)) & \
                     (memory_field < 0.9) & \
                     (light < 0.9) & \
                     (quorum_field >= quorum_threshold_het)
        het_spread &= ~(cyano_protection | algae_protection)
        if t <= 2000:  # Reverted to original
            het_spread &= het_safe_zone
        het_spread_cells = np.where(het_spread)
        if len(het_spread_cells[0]) > spread_limits[HET]:
            indices = np.random.choice(len(het_spread_cells[0]), spread_limits[HET], replace=False)
            het_spread = np.zeros_like(het_spread, dtype=bool)
            het_spread[het_spread_cells[0][indices], het_spread_cells[1][indices]] = True
        new_bacteria[het_spread] = HET
        high_substrate_steps[het_spread] = 0
        het_density = convolve2d((bacteria == HET).astype(int), kernel, mode='same', boundary='wrap')
        death_chance = np.random.rand(N, N)
        death_mask = (bacteria == HET) & (het_density > 6) & (death_chance < 0.05)  # Reverted to original
        death_mask &= ~het_safe_zone  # Skip density-based deaths in safe zone
        new_bacteria[death_mask] = EMPTY

        # Hard-code an HET cell at Step 10 to test survival
        if t == 10:
            new_bacteria[16, 17] = HET

        quorum_nitroso_dynamic = quorum_threshold_nitroso if bloom_phase != "decline" else 1
        quorum_nitox_dynamic = quorum_threshold_nitox if bloom_phase != "decline" else 1

        competition_penalty_nitroso = np.where(cyano_algae_neighbors > 0, 0.2, 1.0)
        effective_spread_nitroso = spread_chance * np.minimum(oxygen * 100, 1.0) * (1 - np.abs(light - 0.5)) * 1.5 * biofilm_bonus * (1 - memory_field) * spread_modifier * metal_memory_boost * competition_penalty_nitroso
        nitroso_spread = empty_cells & \
                         (ammonia > growth_threshold_nitroso * (1 + harmonic_pulse(t))) & \
                         (spread_chance_map < effective_spread_nitroso * temp_growth_modifier(temperature, NITROSO) * (1 + 2 * water_memory_field)) & \
                         (nitrite < 0.005) & \
                         (ammonia < 0.070) & \
                         (quorum_field >= quorum_nitroso_dynamic)
        nitroso_spread &= ~(cyano_protection | algae_protection)
        nitroso_spread_cells = np.where(nitroso_spread)
        if len(nitroso_spread_cells[0]) > spread_limits[NITROSO]:
            indices = np.random.choice(len(nitroso_spread_cells[0]), spread_limits[NITROSO], replace=False)
            nitroso_spread = np.zeros_like(nitroso_spread, dtype=bool)
            nitroso_spread[nitroso_spread_cells[0][indices], nitroso_spread_cells[1][indices]] = True
        new_bacteria[nitroso_spread] = NITROSO
        high_substrate_steps[nitroso_spread] = 0
        nitroso_mask = bacteria == NITROSO
        ammonia_consumed = nitroso_mask * 0.0001
        ammonia -= ammonia_consumed
        nitrite += ammonia_consumed * 0.9
        death_chance = np.random.rand(N, N)
        new_bacteria[(bacteria == NITROSO) & (nitroso_density > 5) & (death_chance < 0.25)] = EMPTY

        competition_penalty_nitox = np.where(cyano_algae_neighbors > 0, 0.7, 1.0)
        effective_spread_nitox = spread_chance * np.minimum(oxygen * 100, 1.0) * (1 - np.abs(light - 0.5)) * 1.5 * biofilm_bonus * (1 - memory_field) * spread_modifier * competition_penalty_nitox
        nitox_spread = empty_cells & \
                       (nitrite > growth_threshold_nitox * (1 + harmonic_pulse(t))) & \
                       (oxygen < 0.01) & \
                       (spread_chance_map < effective_spread_nitox * temp_growth_modifier(temperature, NITOX) * (1 + 2 * water_memory_field)) & \
                       (nitrite > 0.0002) & \
                       (quorum_field >= quorum_nitox_dynamic)
        nitox_spread &= ~(cyano_protection | algae_protection)
        nitox_spread_cells = np.where(nitox_spread)
        if len(nitox_spread_cells[0]) > spread_limits[NITOX]:
            indices = np.random.choice(len(nitox_spread_cells[0]), spread_limits[NITOX], replace=False)
            nitox_spread = np.zeros_like(nitox_spread, dtype=bool)
            nitox_spread[nitox_spread_cells[0][indices], nitox_spread_cells[1][indices]] = True
        new_bacteria[nitox_spread] = NITOX
        high_substrate_steps[nitox_spread] = 0
        nitox_mask = bacteria == NITOX
        nitrite_consumed = nitox_mask * 0.0001
        nitrite -= nitrite_consumed
        nitrate += nitrite_consumed * 0.9
        death_chance = np.random.rand(N, N)
        new_bacteria[(bacteria == NITOX) & (nitox_density > 5) & (death_chance < 0.25)] = EMPTY

        deno_spread_bonus = np.where(nitrifier_neighbors >= 2, 1.2, 1.0)
        effective_spread_deno = spread_chance_deno * (1 - memory_field) * spread_modifier * deno_spread_bonus * metal_memory_boost
        deno_spread = empty_cells & \
                      (nitrate > growth_threshold_deno * (1 + harmonic_pulse(t))) & \
                      (oxygen < 0.002) & \
                      (spread_chance_map < effective_spread_deno * temp_growth_modifier(temperature, DENO) * (1 + 2 * water_memory_field)) & \
                      (quorum_field >= quorum_threshold_deno)
        deno_spread_cells = np.where(deno_spread)
        if len(deno_spread_cells[0]) > spread_limits[DENO]:
            indices = np.random.choice(len(deno_spread_cells[0]), spread_limits[DENO], replace=False)
            deno_spread = np.zeros_like(deno_spread, dtype=bool)
            deno_spread[deno_spread_cells[0][indices], deno_spread_cells[1][indices]] = True
        new_bacteria[deno_spread] = DENO
        high_substrate_steps[deno_spread] = 0
        deno_mask = (bacteria == DENO) & (oxygen < 0.002)
        nitrate_consumed = deno_mask * 0.0001
        nitrate -= nitrate_consumed
        death_chance = np.random.rand(N, N)
        new_bacteria[(bacteria == DENO) & (deno_density > 5) & (death_chance < 0.25)] = EMPTY

        actino_inhibition = 1 - (cyano_count + algae_count) / (N * N * 0.2)
        actino_inhibition = max(0, min(1, actino_inhibition))
        effective_spread_actino = spread_chance_actino * (1 - memory_field) * spread_modifier * actino_inhibition
        actino_spread = empty_cells & \
                        (organic > growth_threshold_actino * (1 + harmonic_pulse(t))) & \
                        (spread_chance_map < effective_spread_actino) & \
                        (quorum_field >= quorum_threshold_actino)
        actino_spread &= ~(cyano_protection | algae_protection | alpha_safe_zone)
        actino_spread_cells = np.where(actino_spread)
        if len(actino_spread_cells[0]) > spread_limits[ACTINO]:
            indices = np.random.choice(len(actino_spread_cells[0]), spread_limits[ACTINO], replace=False)
            actino_spread = np.zeros_like(actino_spread, dtype=bool)
            actino_spread[actino_spread_cells[0][indices], actino_spread_cells[1][indices]] = True
        new_bacteria[actino_spread] = ACTINO
        high_substrate_steps[actino_spread] = 0
        death_chance = np.random.rand(N, N)
        new_bacteria[(bacteria == ACTINO) & (actino_density > 5) & (death_chance < 0.25)] = EMPTY

        alpha_modifier = 1 + min((ammonia.mean() + nitrite.mean()) * 10, 0.1) + 0.5 * harmonic_pulse(t)
        alpha_modifier = np.clip(alpha_modifier, 0, 1.1)
        competition_penalty_alpha = np.where(cyano_algae_neighbors > 0, 0.3, 1.0)
        effective_spread_alpha = spread_chance_alpha * (1 - memory_field) * spread_modifier * alpha_modifier * competition_penalty_alpha
        alpha_spread = empty_cells & \
                       (organic > growth_threshold_alpha * (1 + harmonic_pulse(t))) & \
                       (spread_chance_map < effective_spread_alpha) & \
                       (~soil_zone) & \
                       (quorum_field >= quorum_threshold_alpha)
        alpha_spread &= ~(cyano_protection | algae_protection | het_actino_safe_zone)
        alpha_spread_cells = np.where(alpha_spread)
        if len(alpha_spread_cells[0]) > spread_limits[ALPHA]:
            indices = np.random.choice(len(alpha_spread_cells[0]), spread_limits[ALPHA], replace=False)
            alpha_spread = np.zeros_like(alpha_spread, dtype=bool)
            alpha_spread[alpha_spread_cells[0][indices], alpha_spread_cells[1][indices]] = True
        new_bacteria[alpha_spread] = ALPHA
        high_substrate_steps[alpha_spread] = 0
        death_chance = np.random.rand(N, N)
        new_bacteria[(bacteria == ALPHA) & (alpha_density > 5) & (death_chance < 0.25)] = EMPTY

        effective_spread_ciliad = spread_chance_ciliad
        ciliad_spread = (bacteria == EMPTY) & \
                        (organic > 0.001 * (1 + harmonic_pulse(t))) & \
                        (spread_chance_map < effective_spread_ciliad * temp_growth_modifier(temperature, CILIAD) * (1 + 2 * water_memory_field)) & \
                        (quorum_field >= quorum_threshold_ciliad)
        ciliad_spread &= ~het_safe_zone
        ciliad_spread_cells = np.where(ciliad_spread)
        if len(ciliad_spread_cells[0]) > spread_limits[CILIAD]:
            indices = np.random.choice(len(ciliad_spread_cells[0]), spread_limits[CILIAD], replace=False)
            ciliad_spread = np.zeros_like(ciliad_spread, dtype=bool)
            ciliad_spread[ciliad_spread_cells[0][indices], ciliad_spread_cells[1][indices]] = True
        new_bacteria[ciliad_spread] = CILIAD
        death_chance = np.random.rand(N, N)
        new_bacteria[(bacteria == CILIAD) & (ciliad_density > 5) & (death_chance < 0.25)] = EMPTY
        grazing_rate = 0.00002
        grazing_chance = np.random.rand(N, N)
        grazing_mask = (np.isin(bacteria, [CYANO, ALGAE])) & (grazing_chance < grazing_rate)
        new_bacteria[grazing_mask] = CILIAD
        if np.sum(new_bacteria == CILIAD) > ciliad_carrying_capacity:
            excess = np.sum(new_bacteria == CILIAD) - ciliad_carrying_capacity
            ciliad_indices = np.where(new_bacteria == CILIAD)
            indices_to_remove = np.random.choice(len(ciliad_indices[0]), int(excess), replace=False)
            new_bacteria[ciliad_indices[0][indices_to_remove], ciliad_indices[1][indices_to_remove]] = EMPTY
        starvation_chance = np.random.rand(N, N)
        no_prey = (prey_neighbors == 0) & (bacteria == CILIAD) & (starvation_chance < 0.60)
        new_bacteria[no_prey] = EMPTY

        organic_cons += np.sum(new_bacteria == HET) * 0.0002
        organic_cons += np.sum(new_bacteria == ACTINO) * 0.0002
        organic_cons += np.sum(new_bacteria == ALPHA) * 0.0002
        organic_cons += np.sum(new_bacteria == CILIAD) * 0.0001

        # Mid-depth organic pulse between steps 300–500
        if 300 <= t <= 500:
            organic[42:84, :] += 0.0002

        # Refractory-to-labile organic pulse every 1000 steps
        if t % 1000 == 0:
            organic += 0.001 * (organic > 0.005)

        bacteria = new_bacteria
        bacteria[inert_mask] = EMPTY

        # Handle deaths and nutrient release
        if cyano_growth > 0:
            co2 -= 0.0006 * cyano_growth / (N * N)
            organic -= 0.0003 * cyano_growth / (N * N)
            oxygen += 0.0006 * cyano_growth / (N * N)
        if cyano_death > 0:
            death_mask = (bacteria == CYANO) & (new_bacteria == EMPTY)
            organic[death_mask] += 0.002 * cyano_death / (N * N)
            nitrate[death_mask] += 0.001 * cyano_death / (N * N)
            ammonia[death_mask] += 0.0005 * cyano_death / (N * N)
            if bloom_phase == "decline":
                phosphate[death_mask] += 0.0001 * cyano_death / (N * N)
        if algae_growth > 0:
            co2 -= 0.0006 * algae_growth / (N * N)
            organic -= 0.0003 * algae_growth / (N * N)
            oxygen += 0.0006 * algae_growth / (N * N)
        if algae_death > 0:
            death_mask = (bacteria == ALGAE) & (new_bacteria == EMPTY)
            organic[death_mask] += 0.002 * algae_death / (N * N)
            nitrate[death_mask] += 0.0005 * algae_death / (N * N)
            ammonia[death_mask] += 0.0005 * algae_death / (N * N)
            if bloom_phase == "decline":
                phosphate[death_mask] += 0.0001 * algae_death / (N * N)
        if alpha_count > 0:
            death_mask = (bacteria == ALPHA) & (new_bacteria == EMPTY)
            nitrate[death_mask] += 0.001 * alpha_count / (N * N)

        # Update contrast indices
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

        if len(contrast_cyano) > 0:
            bacteria, organic, organic_prod, ammonia, ammonia_prod, ph, siderophore, consciousness_field, temperature, water_memory_field = apply_tft_logic(
                t, bacteria, organic, organic_prod, ammonia, ammonia_prod, co2, light, dom_refractory, ph,
                contrast_cyano, contrast_oxygen, contrast_nitrate, siderophore, harmonic_pulse, kernel, bloom_phase, consciousness_field, temperature, water_memory_field
            )

        if t in graph_steps:
            # Report min, mean, and max temperatures per depth layer
            temp_layer_0_min = np.min(temperature[depth_layer == 0])
            temp_layer_0_mean = np.mean(temperature[depth_layer == 0])
            temp_layer_0_max = np.max(temperature[depth_layer == 0])
            temp_layer_1_min = np.min(temperature[depth_layer == 1])
            temp_layer_1_mean = np.mean(temperature[depth_layer == 1])
            temp_layer_1_max = np.max(temperature[depth_layer == 1])
            temp_layer_2_min = np.min(temperature[depth_layer == 2])
            temp_layer_2_mean = np.mean(temperature[depth_layer == 2])
            temp_layer_2_max = np.max(temperature[depth_layer == 2])
            temp_layer_3_min = np.min(temperature[depth_layer == 3])
            temp_layer_3_mean = np.mean(temperature[depth_layer == 3])
            temp_layer_3_max = np.max(temperature[depth_layer == 3])
            log_msg = (f"Bloom Conditions - Memory Mean: {np.mean(memory_field):.4f}, Bloom Ready Fraction: {np.mean(awareness_field):.4f}, Bloom Trigger: {bloom_trigger}\n"
                       f"Step {t}: CYANO={np.sum(bacteria == CYANO)}, ALGAE={np.sum(bacteria == ALGAE)}, "
                       f"HET={np.sum(bacteria == HET)}, NITROSO={np.sum(bacteria == NITROSO)}, NITOX={np.sum(bacteria == NITOX)}, DENO={np.sum(bacteria == DENO)}, "
                       f"ACTINO={np.sum(bacteria == ACTINO)}, ALPHA={np.sum(bacteria == ALPHA)}, CILIAD={np.sum(bacteria == CILIAD)}, "
                       f"CO2={co2.mean():.4f}, Biofilm={biofilm.mean():.4f}, Organic={np.mean(organic):.4f}, "
                       f"Max Organic={np.max(organic):.4f}, NH3={ammonia.mean():.4f}, NO2-={nitrite.mean():.4f}, NO3-={nitrate.mean():.4f}, O2={oxygen.mean():.4f}, pH={ph.mean():.2f}, "
                       f"PO4={phosphate.mean():.4f}, Consciousness={np.mean(consciousness_field):.4f}, "
                       f"Temp Layer 0 Min/Mean/Max={temp_layer_0_min:.2f}/{temp_layer_0_mean:.2f}/{temp_layer_0_max:.2f}°F, "
                       f"Temp Layer 1 Min/Mean/Max={temp_layer_1_min:.2f}/{temp_layer_1_mean:.2f}/{temp_layer_1_max:.2f}°F, "
                       f"Temp Layer 2 Min/Mean/Max={temp_layer_2_min:.2f}/{temp_layer_2_mean:.2f}/{temp_layer_2_max:.2f}°F, "
                       f"Temp Layer 3 Min/Mean/Max={temp_layer_3_min:.2f}/{temp_layer_3_mean:.2f}/{temp_layer_3_max:.2f}°F")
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

    if t in spatial_plot_steps:
        spatial_data[t] = bacteria.copy()

finally:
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
            bacteria_grid = spatial_data.get(step, np.zeros((N, N), dtype=int))
            if not isinstance(bacteria_grid, np.ndarray):
                bacteria_grid = np.zeros((N, N), dtype=int)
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
    plt.close()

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
    plt.close()