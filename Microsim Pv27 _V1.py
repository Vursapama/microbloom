import numpy as np
import matplotlib.pyplot as plt
from scipy.special import expit

# --- CSN+TE V27 ARCHITECTURAL CONSTANTS ---
N_TAX_BASELINE = 0.12           # The N-contribution (12% energy loss to the medium)
CONSENSUS_ANCHOR = 2.0          # The beta penalty enforcing triad agreement
SIGMOID_KNEE = 0.50             # Regime transition threshold for TE
APERTURE = 1.25                 # Boundary for maximum active growth

# --- MICROBIAL STATE VARIABLES ---
# Guilds: [0: CYANO, 1: ALGAE, 2: HET, 3: NITROSO, 4: NITOX, 5: DENITRO]
pop = np.array([10.0, 5.0, 50.0, 10.0, 10.0, 5.0]) 
biofilm = np.zeros(6)

# Resources: [NH3, NO2, NO3, O2, CO2, LAB, REF]
res = np.array([0.05, 0.01, 0.10, 0.25, 0.05, 0.50, 0.10])
pH = 7.2  # Starting pH

# System Metrics
TE_eq = 0.0
Hz_mean = 0.1
history = []

def calculate_consensus_penalty(pop):
    """
    Evaluates the 'Rule of Three'.
    Producers (0,1), Consumers (2), Recyclers (3,4,5) must remain in harmonic balance.
    If variance is high, the consensus penalty scales up to throttle the dominant estimator.
    """
    producers = pop[0] + pop[1]
    consumers = pop[2]
    recyclers = pop[3] + pop[4] + pop[5]
    
    total = producers + consumers + recyclers + 1e-6
    shares = np.array([producers, consumers, recyclers]) / total
    
    # Calculate divergence from perfect consensus (1/3 each)
    variance = np.sum((shares - 1/3)**2)
    
    # Apply the 2.0x Consensus Anchor
    penalty = 1.0 - (variance * CONSENSUS_ANCHOR)
    return max(0.1, penalty) # Never completely stop, but heavily throttle

def calculate_te_and_hz(pop, res, prev_pH, current_pH):
    """
    Tension Energy (TE) is the friction of the system.
    Hz_mean (C-pulse) accelerates when TE is high (system panic/survival).
    """
    resource_scarcity = np.sum(res == 0) * 0.1
    pH_stress = abs(7.2 - current_pH) * 0.2
    
    # TE is a function of resource scarcity, pH stress, and lack of consensus
    raw_te = resource_scarcity + pH_stress + (1.0 - calculate_consensus_penalty(pop))
    
    # Smooth TE using the sigmoid aperture (v27 crossfade)
    smoothed_te = expit((raw_te - SIGMOID_KNEE) * APERTURE)
    
    # C-Pulse accelerates under tension (Time dilation Axiom)
    hz = 0.1 + (smoothed_te * 4.0) 
    
    return smoothed_te, hz

def step_simulation(pop, biofilm, res, pH, TE_eq, Hz_mean):
    # Unpack resources
    NH3, NO2, NO3, O2, CO2, LAB, REF = res
    
    # 1. Open System Active Gain (Gas Exchange)
    # The system attempts to compensate for resource deficits (Make-up Gain)
    O2 += (0.25 - O2) * 0.05   
    CO2 += (0.05 - CO2) * 0.05 
    
    # Dynamic N-Tax based on system tension
    current_n_tax = N_TAX_BASELINE + (TE_eq * 0.2)
    consensus_mod = calculate_consensus_penalty(pop)
    
    # 2. Metabolic Processing (The S-Field Updates)
    new_pop = np.copy(pop)
    
    # -- Guild 0: CYANO (Producers)
    # Cyano takes N-tax and consensus penalty. If consensus is broken, growth stalls.
    if O2 > 0.01 and CO2 > 0.01:
        growth = pop[0] * 0.08 * (CO2/(CO2+0.1)) * consensus_mod * (1.0 - current_n_tax)
        new_pop[0] += growth
        CO2 -= growth * 0.5
        O2 += growth * 0.4
        LAB += growth * 0.1 # Exudates
        
    # -- Guild 2: HETEROTROPHS (Consumers)
    if LAB > 0.01 and O2 > 0.01:
        growth = pop[2] * 0.15 * (LAB/(LAB+0.1)) * (O2/(O2+0.1)) * consensus_mod * (1.0 - current_n_tax)
        new_pop[2] += growth
        LAB -= growth * 1.2
        O2 -= growth * 0.8
        CO2 += growth * 0.6
        NH3 += growth * 0.3 # Ammonification
        
    # -- Guild 3: NITROSO (Ammonia Oxidizers)
    if NH3 > 0.01 and O2 > 0.01:
        growth = pop[3] * 0.1 * (NH3/(NH3+0.05)) * consensus_mod * (1.0 - current_n_tax)
        new_pop[3] += growth
        NH3 -= growth * 1.5
        O2 -= growth * 1.0
        NO2 += growth * 1.4
        pH -= growth * 0.01 # Nitrification consumes alkalinity

    # 3. Regime Transition (The Sigmoid Knee)
    # As TE crosses the knee, populations abandon active growth and convert to Biofilm
    biofilm_conversion_rate = expit((TE_eq - SIGMOID_KNEE) * 2.0) * 0.1
    for i in range(len(pop)):
        transfer = new_pop[i] * biofilm_conversion_rate
        new_pop[i] -= transfer
        biofilm[i] += transfer

    # Base mortality (Returns to LAB and REF)
    death = new_pop * 0.02 * (1.0 + TE_eq)
    new_pop -= death
    LAB += np.sum(death) * 0.6
    REF += np.sum(death) * 0.4
    
    # Prevent negative resources
    res = np.clip(np.array([NH3, NO2, NO3, O2, CO2, LAB, REF]), 0.0, None)
    new_pop = np.clip(new_pop, 0.0, None)
    
    # Calculate new TE and Hz
    new_TE, new_Hz = calculate_te_and_hz(new_pop, res, pH, pH)
    
    return new_pop, biofilm, res, pH, new_TE, new_Hz

# --- RUN SIMULATION ---
steps = 20000
log_interval = 1000

print("--- CSN+TE MICROBIAL SIMULATOR (BUILD v28) ---")
for step in range(steps):
    pop, biofilm, res, pH, TE_eq, Hz_mean = step_simulation(pop, biofilm, res, pH, TE_eq, Hz_mean)
    
    # Dynamic pH buffering (simulating substrate buffering capacity)
    if pH < 6.0:
        pH += 0.01 # Minimal recovery due to substrate
        
    history.append(np.concatenate((pop, biofilm, res, [pH, TE_eq, Hz_mean])))
    
    if step % log_interval == 0 or step == steps - 1:
        p_str = f"CYANO={int(pop[0]):d}, ALGAE={int(pop[1]):d}, HET={int(pop[2]):d}, NITROSO={int(pop[3]):d}"
        sys_str = f"pH={pH:.2f}, TE_eq={TE_eq:.4f}, Hz={Hz_mean:.4f}"
        print(f"Step {step:5d}: {p_str} | {sys_str}")

# Visualization matrix could be generated from 'history' array here.