import numpy as np
import matplotlib.pyplot as plt
from scipy.special import expit

# --- CSN+TE V28.2 ARCHITECTURAL CONSTANTS ---
N_TAX_BASELINE = 0.12           # The N-contribution (12% energy loss to the medium)
CONSENSUS_ANCHOR = 2.0          # The beta penalty enforcing triad agreement
SIGMOID_KNEE = 0.50             # Regime transition threshold for TE
APERTURE = 1.25                 # Boundary for maximum active growth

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
    
    # Softened floor: A broken consensus slows growth by 50% max, preventing total stall
    return max(0.5, penalty) 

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
    
    # C-Pulse accelerates under tension
    hz = 0.1 + (smoothed_te * 4.0) 
    
    return smoothed_te, hz

def step_simulation(pop, biofilm, res, pH, TE_eq, Hz_mean):
    # Unpack resources
    NH3, NO2, NO3, O2, CO2, LAB, REF = res
    
    # 1. Open System Active Gain (Gas Exchange Make-up Gain)
    O2 += (0.35 - O2) * 0.2    
    CO2 += (0.15 - CO2) * 0.2  
    
    current_n_tax = N_TAX_BASELINE + (TE_eq * 0.1) 
    consensus_mod = calculate_consensus_penalty(pop)
    
    # 2. Metabolic Processing (The S-Field Updates with Pauli Exclusion Caps)
    new_pop = np.copy(pop)
    
    # -- Guild 0: CYANO & Guild 1: ALGAE (Producers)
    if O2 > 0.01 and CO2 > 0.01:
        # Cyano
        potential_growth_c = pop[0] * 0.08 * (CO2/(CO2+0.1)) * consensus_mod * (1.0 - current_n_tax)
        growth_c = min(potential_growth_c, CO2 / 0.5) # Hard cap based on available CO2
        new_pop[0] += growth_c
        CO2 -= growth_c * 0.5
        O2 += growth_c * 0.4
        LAB += growth_c * 0.1
        
        # Algae
        potential_growth_a = pop[1] * 0.06 * (CO2/(CO2+0.1)) * consensus_mod * (1.0 - current_n_tax)
        growth_a = min(potential_growth_a, CO2 / 0.4) 
        new_pop[1] += growth_a
        CO2 -= growth_a * 0.4
        O2 += growth_a * 0.5
        LAB += growth_a * 0.05

    # -- Guild 2: HETEROTROPHS (Consumers)
    if LAB > 0.01 and O2 > 0.01:
        potential_growth_h = pop[2] * 0.15 * (LAB/(LAB+0.1)) * (O2/(O2+0.1)) * consensus_mod * (1.0 - current_n_tax)
        growth_h = min(potential_growth_h, LAB / 1.2, O2 / 0.8) # Cap by limiting resource
        new_pop[2] += growth_h
        LAB -= growth_h * 1.2
        O2 -= growth_h * 0.8
        CO2 += growth_h * 0.6
        NH3 += growth_h * 0.3
        
    # -- Guild 3: NITROSO & Guild 4: NITOX & Guild 5: DENITRO (Recyclers)
    if NH3 > 0.01 and O2 > 0.01:
        potential_growth_ns = pop[3] * 0.1 * (NH3/(NH3+0.05)) * consensus_mod * (1.0 - current_n_tax)
        growth_ns = min(potential_growth_ns, NH3 / 1.5, O2 / 1.0)
        new_pop[3] += growth_ns
        NH3 -= growth_ns * 1.5
        O2 -= growth_ns * 1.0
        NO2 += growth_ns * 1.4
        pH -= growth_ns * 0.01
        
    if NO2 > 0.01 and O2 > 0.01:
        potential_growth_nx = pop[4] * 0.09 * (NO2/(NO2+0.05)) * consensus_mod * (1.0 - current_n_tax)
        growth_nx = min(potential_growth_nx, NO2 / 1.5, O2 / 0.5)
        new_pop[4] += growth_nx
        NO2 -= growth_nx * 1.5
        O2 -= growth_nx * 0.5
        NO3 += growth_nx * 1.4
        pH -= growth_nx * 0.005

    # 3. Regime Transition (The Sigmoid Knee)
    biofilm_conversion_rate = expit((TE_eq - SIGMOID_KNEE) * 2.0) * 0.002 
    for i in range(len(pop)):
        transfer = new_pop[i] * biofilm_conversion_rate
        new_pop[i] -= transfer
        biofilm[i] += transfer

    # Base mortality returns to LAB and REF
    death = new_pop * 0.002 * (1.0 + TE_eq) 
    new_pop -= death
    LAB += np.sum(death) * 0.6
    REF += np.sum(death) * 0.4
    
    # Prevent negative resources
    res = np.clip(np.array([NH3, NO2, NO3, O2, CO2, LAB, REF]), 0.0, None)
    new_pop = np.clip(new_pop, 0.0, None)
    
    # Calculate new TE and Hz
    new_TE, new_Hz = calculate_te_and_hz(new_pop, res, pH, pH)
    
    return new_pop, biofilm, res, pH, new_TE, new_Hz

def plot_simulation_results(history):
    history = np.array(history)
    steps = np.arange(len(history))
    
    # Slices for unpacking history array
    pop_hist = history[:, 0:6]
    biofilm_hist = history[:, 6:12]
    res_hist = history[:, 12:19]
    ph_hist = history[:, 19]
    te_hist = history[:, 20]
    hz_hist = history[:, 21]

    # --- Plot 1: Population Dynamics ---
    plt.figure(figsize=(12, 6))
    labels = ["CYANO", "ALGAE", "HET", "NITROSO", "NITOX", "DENITRO"]
    for i, label in enumerate(labels):
        plt.plot(steps, pop_hist[:, i], label=label, linewidth=2)
    plt.xlabel("Timestep")
    plt.ylabel("Population Density")
    plt.title("Microbial Population Dynamics (CSN+TE v28.2)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --- Plot 2: Resource and Chemical State ---
    plt.figure(figsize=(12, 6))
    res_labels = ["NH3", "NO2", "NO3", "O2", "CO2", "LAB", "REF"]
    for i, label in enumerate(res_labels):
        plt.plot(steps, res_hist[:, i], label=label, linestyle='--')
    
    # Add pH on secondary axis
    ax = plt.gca()
    ax2 = ax.twinx()
    ax2.plot(steps, ph_hist, color='black', label="pH", linewidth=2.5)
    ax2.set_ylabel("pH Level")
    
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Resource Concentration")
    plt.title("System Chemistry & Resources")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax.grid(True)
    plt.tight_layout()
    plt.show()

    # --- Plot 3: TE / Resolution Diagnostics ---
    plt.figure(figsize=(12, 6))
    plt.plot(steps, te_hist, label="TE Equilibrium (System Friction)", color='red')
    plt.plot(steps, hz_hist, label="Hz Mean (C-Pulse)", color='purple')
    plt.plot(steps, np.sum(biofilm_hist, axis=1) * 0.05, label="Total Biofilm (Scaled)", color='green')
    plt.xlabel("Timestep")
    plt.ylabel("Metric Value")
    plt.title("Tension Energy (TE) & Structural Diagnostics")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# --- INITIALIZATION & RUN ---
if __name__ == "__main__":
    pop = np.array([30.0, 10.0, 30.0, 15.0, 10.0, 5.0]) 
    biofilm = np.zeros(6)
    res = np.array([0.05, 0.01, 0.10, 0.35, 0.15, 0.50, 0.10])
    pH = 7.2
    TE_eq = 0.0
    Hz_mean = 0.1
    
    steps = 20000
    log_interval = 2000
    history = []

    print("--- CSN+TE MICROBIAL SIMULATOR (BUILD v28.2) ---")
    print("Initiating Open System with Thermodynamic Caps...")
    
    for step in range(steps):
        pop, biofilm, res, pH, TE_eq, Hz_mean = step_simulation(pop, biofilm, res, pH, TE_eq, Hz_mean)
        
        # Dynamic pH buffering
        if pH < 6.5:
            pH += 0.005 
            
        history.append(np.concatenate((pop, biofilm, res, [pH, TE_eq, Hz_mean])))
        
        if step % log_interval == 0 or step == steps - 1:
            p_str = f"CYA={int(pop[0]):d}, ALG={int(pop[1]):d}, HET={int(pop[2]):d}, NS={int(pop[3]):d}"
            sys_str = f"pH={pH:.2f}, TE={TE_eq:.4f}, Hz={Hz_mean:.4f}"
            print(f"Step {step:5d}: {p_str} | {sys_str}")
            
    print("Simulation Complete. Generating Graphs...")
    plot_simulation_results(history)