import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from scipy.special import expit

# --- CSN+TE V29.9 SPATIAL CONSTANTS ---
GRID_SIZE = 50
N_TAX_BASELINE = 0.12           
CONSENSUS_ANCHOR = 2.0          
SIGMOID_KNEE = 0.50             
APERTURE = 1.25                 
QS_THRESHOLD = 1.5              

# Diffusion Kernel (Laplacian)
KERNEL = np.array([[0.05, 0.2, 0.05], 
                   [0.2, -1.0, 0.2], 
                   [0.05, 0.2, 0.05]])

def diffuse(grid, rate):
    return grid + rate * convolve2d(grid, KERNEL, mode='same', boundary='wrap')

def get_global_consensus(pop_grids):
    producers = np.sum(pop_grids[0]) + np.sum(pop_grids[1])
    consumers = np.sum(pop_grids[2])
    recyclers = np.sum(pop_grids[3]) + np.sum(pop_grids[4]) + np.sum(pop_grids[5])
    
    total = producers + consumers + recyclers + 1e-6
    shares = np.array([producers, consumers, recyclers]) / total
    variance = np.sum((shares - 1/3)**2)
    penalty = 1.0 - (variance * CONSENSUS_ANCHOR)
    return max(0.4, penalty)

def step_spatial_simulation(step, pop, biofilm, res, pH, TE_eq):
    NH3, NO2, NO3, O2, CO2, LAB, REF, QS = res
    CYA, ALG, HET, NS, NX, DEN = pop
    
    # 1. MACRO ENVIRONMENT & PULSE 
    light_cycle = max(0.1, 0.5 + 0.5 * np.sin(step / 100.0)) 
    Temp = 22.0 + (4.0 * light_cycle) 
    temp_mod = Temp / 24.0 
    
    # SPATIAL DIFFUSION
    O2 = diffuse(O2, 0.2); CO2 = diffuse(CO2, 0.2)
    NH3 = diffuse(NH3, 0.05); NO2 = diffuse(NO2, 0.05); NO3 = diffuse(NO3, 0.05)
    LAB = diffuse(LAB, 0.02); REF = diffuse(REF, 0.01)
    QS = diffuse(QS, 0.08) 
    
    # v29.9 FIX: 10x slower bacterial diffusion to maintain distinct clumpy colonies!
    CYA = diffuse(CYA, 0.0002); ALG = diffuse(ALG, 0.0002)
    HET = diffuse(HET, 0.0005) 
    NS = diffuse(NS, 0.0001); NX = diffuse(NX, 0.0001)
    
    # Active Gain
    O2 += (0.60 - O2) * 0.04 * (1.0 + light_cycle)
    CO2 += (0.20 - CO2) * 0.04 * (1.0 + light_cycle)
    
    # Thermodynamic Sludge Breakdown
    ref_decay = REF * 0.015 * temp_mod
    REF -= ref_decay
    LAB += ref_decay * 0.6
    CO2 += ref_decay * 0.4
    
    consensus_mod = get_global_consensus([CYA, ALG, HET, NS, NX, DEN])
    current_n_tax = N_TAX_BASELINE + (TE_eq * 0.1) 
    
    # 2. QUORUM SENSING (QS) PRODUCTION
    total_biomass = CYA + ALG + HET + NS + NX
    QS += total_biomass * 0.05
    QS -= QS * 0.03 
    
    # 3. VECTORIZED MASS-BALANCED METABOLISM 
    
    mask_c = (O2 > 0.005) & (CO2 > 0.005)
    growth_c = np.zeros_like(CYA)
    pot_c = CYA[mask_c] * 0.15 * temp_mod * (CO2[mask_c]/(CO2[mask_c]+0.1)) * light_cycle * consensus_mod * (1.0 - current_n_tax)
    growth_c[mask_c] = np.maximum(0.0, np.minimum(pot_c, (CO2[mask_c] * 0.5) / 2.0))
    CYA += growth_c; CO2 -= growth_c * 2.0; O2 += growth_c * 0.8; LAB += growth_c * 0.2
        
    mask_a = ((NO3 > 0.002) | (NH3 > 0.002)) & (CO2 > 0.005)
    growth_a = np.zeros_like(ALG)
    n_source = np.maximum(NO3[mask_a], NH3[mask_a])
    pot_a = ALG[mask_a] * 0.12 * temp_mod * (CO2[mask_a]/(CO2[mask_a]+0.1)) * (n_source/(n_source+0.05)) * max(0.4, light_cycle) * consensus_mod * (1.0 - current_n_tax)
    growth_a[mask_a] = np.maximum(0.0, np.minimum(pot_a, np.minimum((CO2[mask_a] * 0.5) / 1.5, (n_source * 0.5) / 0.5)))
    ALG += growth_a; CO2 -= growth_a * 1.5; O2 += growth_a * 0.9; LAB += growth_a * 0.1
    
    use_nh3 = mask_a & (NH3 >= NO3); use_no3 = mask_a & (NH3 < NO3)
    NH3[use_nh3] -= growth_a[use_nh3] * 0.5; NO3[use_no3] -= growth_a[use_no3] * 0.5

    mask_h = (LAB > 0.005) & (O2 > 0.005)
    growth_h = np.zeros_like(HET)
    pot_h = HET[mask_h] * 0.20 * temp_mod * (LAB[mask_h]/(LAB[mask_h]+0.1)) * (O2[mask_h]/(O2[mask_h]+0.1)) * consensus_mod * (1.0 - current_n_tax)
    growth_h[mask_h] = np.maximum(0.0, np.minimum(pot_h, np.minimum((LAB[mask_h] * 0.5) / 1.5, ((O2[mask_h] - 0.001) * 0.5) / 1.0)))
    HET += growth_h; LAB -= growth_h * 1.5; O2 -= growth_h * 1.0; CO2 += growth_h * 1.0; NH3 += growth_h * 0.5
        
    mask_ns = (NH3 > 0.005) & (O2 > 0.005)
    growth_ns = np.zeros_like(NS)
    pot_ns = NS[mask_ns] * 0.18 * temp_mod * (NH3[mask_ns]/(NH3[mask_ns]+0.05)) * consensus_mod * (1.0 - current_n_tax)
    growth_ns[mask_ns] = np.maximum(0.0, np.minimum(pot_ns, np.minimum((NH3[mask_ns] * 0.5) / 1.5, ((O2[mask_ns] - 0.001) * 0.5) / 1.5)))
    NS += growth_ns; NH3 -= growth_ns * 1.5; O2 -= growth_ns * 1.5; NO2 += growth_ns * 2.0
        
    mask_nx = (NO2 > 0.005) & (O2 > 0.005)
    growth_nx = np.zeros_like(NX)
    pot_nx = NX[mask_nx] * 0.15 * temp_mod * (NO2[mask_nx]/(NO2[mask_nx]+0.05)) * consensus_mod * (1.0 - current_n_tax)
    growth_nx[mask_nx] = np.maximum(0.0, np.minimum(pot_nx, np.minimum((NO2[mask_nx] * 0.5) / 2.0, ((O2[mask_nx] - 0.001) * 0.5) / 1.0)))
    NX += growth_nx; NO2 -= growth_nx * 2.0; O2 -= growth_nx * 1.0; NO3 += growth_nx * 2.0

    pop = [CYA, ALG, HET, NS, NX, DEN]

    # 4. REGIME TRANSITION & DEATH
    global_biofilm_rate = expit((TE_eq - SIGMOID_KNEE) * 2.0) * 0.003 
    local_qs_trigger = (QS > QS_THRESHOLD) * 0.015 
    
    combined_transfer_rate = global_biofilm_rate + local_qs_trigger

    for i in range(len(pop)):
        transfer = pop[i] * combined_transfer_rate
        pop[i] -= transfer
        biofilm[i] += transfer
        
        decay_b = biofilm[i] * 0.001
        biofilm[i] -= decay_b
        REF += decay_b * 0.8
        LAB += decay_b * 0.2

    death_rates = [0.002, 0.002, 0.002, 0.001, 0.001, 0.001]
    for i in range(len(pop)):
        death = pop[i] * death_rates[i] * (1.0 + TE_eq)
        pop[i] -= death
        LAB += death * 0.6
        REF += death * 0.4
    
    pop = [np.clip(p, 0.0, None) for p in pop]
    res = [np.clip(r, 0.0, None) for r in [NH3, NO2, NO3, O2, CO2, LAB, REF, QS]] 
    
    resource_scarcity = np.sum(np.mean(res[:7], axis=(1,2)) == 0) * 0.1
    pH_recovery = (7.2 - pH) * 0.01
    pH += pH_recovery - np.mean(growth_ns)*0.005 - np.mean(growth_nx)*0.005
    pH_stress = abs(7.2 - pH) * 0.2
    
    raw_te = resource_scarcity + pH_stress + (1.0 - consensus_mod)
    TE_eq = expit((raw_te - SIGMOID_KNEE) * APERTURE)
    Hz_mean = 0.1 + (TE_eq * 4.0)
    
    return pop, biofilm, res, pH, TE_eq, Hz_mean, Temp

def plot_global_telemetry(history):
    history = np.array(history)
    steps = history[:, 0]
    
    pop_hist = history[:, 1:7]
    biofilm_hist = history[:, 7]
    res_hist = history[:, 8:15]
    qs_hist = history[:, 15]
    ph_hist = history[:, 16]
    te_hist = history[:, 17]
    hz_hist = history[:, 18]
    temp_hist = history[:, 19]

    fig, axes = plt.subplots(4, 1, figsize=(14, 18))
    fig.suptitle("CSN+TE Global Telemetry Dashboard (Build v29.9)", fontsize=18)

    labels = ["CYANO", "ALGAE", "HET", "NITROSO", "NITOX", "DENITRO"]
    for i, label in enumerate(labels):
        axes[0].plot(steps, pop_hist[:, i], label=label, linewidth=2)
    axes[0].set_ylabel("Global Biomass Sum")
    axes[0].set_title("Total Population Dynamics (Spatial Sum)")
    axes[0].legend(loc='upper left')
    axes[0].grid(True)

    res_labels = ["NH3", "NO2", "NO3", "O2", "CO2", "LAB", "REF"]
    for i, label in enumerate(res_labels):
        axes[1].plot(steps, res_hist[:, i], label=label, linestyle='--')
    ax_ph = axes[1].twinx()
    ax_ph.plot(steps, ph_hist, color='black', label="pH", linewidth=2.5)
    ax_ph.set_ylabel("pH Level")
    axes[1].set_ylabel("Mean Concentration")
    axes[1].set_title("Global Nutrient Exchange & pH")
    axes[1].legend(loc="upper left")
    ax_ph.legend(loc="upper right")
    axes[1].grid(True)

    axes[2].plot(steps, qs_hist, label="Mean Quorum Autoinducers (QS)", color='magenta', linewidth=2)
    axes[2].plot(steps, biofilm_hist * 0.1, label="Total Biofilm Matrix (Scaled)", color='green', linewidth=2)
    axes[2].axhline(y=QS_THRESHOLD, color='r', linestyle=':', label="QS Structural Threshold")
    axes[2].set_ylabel("Concentration / Mass")
    axes[2].set_title("Quorum Sensing & Structural Deposition")
    axes[2].legend(loc="upper left")
    axes[2].grid(True)

    axes[3].plot(steps, te_hist, label="Tension Energy (TE)", color='red', linewidth=2)
    axes[3].plot(steps, hz_hist, label="Comparator Pulse (Hz)", color='purple', linewidth=2)
    ax_temp = axes[3].twinx()
    ax_temp.plot(steps, temp_hist, label="Temperature (°C)", color='orange', linestyle='-.')
    ax_temp.set_ylabel("Temperature (°C)")
    axes[3].set_ylabel("Structural Metrics")
    axes[3].set_title("System Tension, C-Pulse, & Temperature")
    axes[3].legend(loc="upper left")
    ax_temp.legend(loc="upper right")
    axes[3].grid(True)

    plt.tight_layout()
    plt.show()

# --- INITIALIZATION & EXECUTION ---
if __name__ == "__main__":
    print("--- CSN+TE MICROBIAL SPATIAL ENGINE (BUILD v29.9) ---")
    print("Running Full Spatial + Telemetry Capture...")
    
    def seed_grid(base, spots, intensity):
        grid = np.full((GRID_SIZE, GRID_SIZE), base)
        for _ in range(spots):
            x, y = np.random.randint(0, GRID_SIZE, 2)
            grid[x,y] += intensity
        for _ in range(10): 
            grid = diffuse(grid, 0.2)
        return grid

    pop = [
        seed_grid(0.01, 5, 0.5),  # Cyano
        seed_grid(0.01, 3, 0.5),  # Algae 
        seed_grid(0.01, 8, 1.0),  # Het
        seed_grid(0.01, 4, 0.5),  # Nitroso
        seed_grid(0.01, 4, 0.5),  # Nitox
        np.zeros((GRID_SIZE, GRID_SIZE)) 
    ]
    biofilm = [np.zeros((GRID_SIZE, GRID_SIZE)) for _ in range(6)]
    
    res = [
        np.full((GRID_SIZE, GRID_SIZE), 0.05), # NH3
        np.full((GRID_SIZE, GRID_SIZE), 0.01), # NO2
        np.full((GRID_SIZE, GRID_SIZE), 0.10), # NO3
        np.full((GRID_SIZE, GRID_SIZE), 0.35), # O2
        np.full((GRID_SIZE, GRID_SIZE), 0.15), # CO2
        seed_grid(0.0, 10, 0.5),               # LAB 
        np.full((GRID_SIZE, GRID_SIZE), 0.05), # REF
        np.zeros((GRID_SIZE, GRID_SIZE))       # QS 
    ]
    
    pH = 7.2
    TE_eq = 0.4
    Hz_mean = 1.0
    
    steps = 5000
    history = []
    snapshots = []
    capture_intervals = [0, 1000, 2000, 3000, 4000, 4999] 
    
    for step in range(steps):
        pop, biofilm, res, pH, TE_eq, Hz_mean, Temp = step_spatial_simulation(step, pop, biofilm, res, pH, TE_eq)
        
        global_pop = [np.sum(p) for p in pop]
        global_biofilm = np.sum(biofilm)
        global_res = [np.mean(r) for r in res] 
        
        history.append([
            step, *global_pop, global_biofilm, *global_res[:7], global_res[7], pH, TE_eq, Hz_mean, Temp
        ])
        
        if step in capture_intervals:
            print(f"Captured Step {step:4d} | Global QS={global_res[7]:.3f} | Temp={Temp:.1f}C")
            
            # v29.9 FIX: Auto-Scaling Lenses for crisp spatial maps!
            total_bact_grid = pop[0] + pop[1] + pop[2] + pop[3] + pop[4]
            dynamic_max_density = max(1.0, np.percentile(total_bact_grid, 98))
            dynamic_max_qs = max(1.0, np.percentile(res[7], 98))
            
            rgb = np.zeros((GRID_SIZE, GRID_SIZE, 3))
            rgb[:,:,0] = pop[2] / dynamic_max_density 
            rgb[:,:,1] = (pop[0] + pop[1]) / dynamic_max_density 
            rgb[:,:,2] = (pop[3] + pop[4]) / dynamic_max_density 
            
            snapshots.append({
                'step': step,
                'bact_rgb': np.clip(rgb, 0, 1),
                'qs': res[7].copy(), 
                'qs_vmax': dynamic_max_qs, # Store the specific camera setting for this frame
                'lab': res[5].copy() 
            })

    print("\nSimulation complete! Rendering Telemetry and Storyboard...")
    
    plot_global_telemetry(history)
    
    num_snaps = len(snapshots)
    fig, axes = plt.subplots(3, num_snaps, figsize=(4 * num_snaps, 10))
    fig.suptitle("CSN+TE Spatial Dynamics - Auto-Scaled Optical Lenses", fontsize=20)
    
    for idx, snap in enumerate(snapshots):
        axes[0, idx].imshow(snap['bact_rgb'])
        axes[0, idx].set_title(f"Step {snap['step']}\nBiomass Map")
        axes[0, idx].axis('off')
        
        # Now QS will perfectly reveal the chemical gradients without blowing out to solid color
        im_qs = axes[1, idx].imshow(snap['qs'], cmap='magma', vmin=0, vmax=snap['qs_vmax'])
        axes[1, idx].set_title("Quorum Sensing (QS)")
        axes[1, idx].axis('off')
        
        im_lab = axes[2, idx].imshow(snap['lab'], cmap='YlOrBr', vmin=0)
        axes[2, idx].set_title("Labile Carbon (Food)")
        axes[2, idx].axis('off')

    plt.tight_layout()
    plt.show()