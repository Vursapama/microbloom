import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from scipy.special import expit

# --- CSN+TE V32.2: THE DYNAMIC CONSENSUS BUILD ---
GRID_SIZE = 50
N_TAX_BASELINE = 0.05           # Low base drag for better "Flow"
CONSENSUS_ANCHOR = 1.8          # Balanced sensitivity
SIGMOID_KNEE = 0.70             # Tension acts as a late-stage governor
APERTURE = 1.60                 
QS_THRESHOLD = 1.0              
INTERFERENCE_K = 1.0            # Elastic boundaries for "Middle Organization"

# Fluid Dynamics (Laminar Drift)
V_X, V_Y = 1, 0 
FLOW_FREQ = 30

KERNEL = np.array([[0.05, 0.2, 0.05], [0.2, -1.0, 0.2], [0.05, 0.2, 0.05]])

def diffuse(grid, rate):
    return grid + rate * convolve2d(grid, KERNEL, mode='same', boundary='wrap')

def advect_smooth(grid, vx, vy):
    return diffuse(np.roll(np.roll(grid, vx, axis=1), vy, axis=0), 0.02)

def get_triadic_consensus(pop_grids, growth_rates):
    """UPM Consensus: Targets the Middle Point of Organization"""
    total_pop = sum(np.sum(p) for p in pop_grids) + 1e-6
    shares = np.array([
        np.sum(pop_grids[0]+pop_grids[1]), # Producers
        np.sum(pop_grids[2]),              # Consumers
        np.sum(pop_grids[3]+pop_grids[4]+pop_grids[5]) # Recyclers
    ]) / total_pop
    
    variance = np.sum((shares - 1/3)**2)
    # Metabolic Tension: Difference between Energy Production and Recycling
    metabolic_strain = abs((growth_rates[0]+growth_rates[1]) - (growth_rates[3]+growth_rates[4])) * 1.2
    
    consensus = 1.0 - (variance * CONSENSUS_ANCHOR) - metabolic_strain
    return np.clip(consensus, 0.1, 1.0)

def step_spatial_simulation(step, pop, biofilm, res, pH, TE_eq, prev_growth):
    NH3, NO2, NO3, O2, CO2, LAB, REF, QS = res
    CYA, ALG, HET, NS, NX, DEN = pop
    
    light = max(0.1, 0.5 + 0.5 * np.sin(step / 100.0)) 
    temp_mod = (22.0 + (4.0 * light)) / 24.0 
    
    # 1. THE FLOW
    if step % FLOW_FREQ == 0:
        for i in range(len(res)): res[i] = advect_smooth(res[i], V_X, V_Y)

    O2, CO2 = diffuse(O2, 0.08), diffuse(CO2, 0.2)
    NH3, NO2, NO3 = diffuse(NH3, 0.05), diffuse(NO2, 0.05), diffuse(NO3, 0.05)
    LAB, REF, QS = diffuse(LAB, 0.02), diffuse(REF, 0.01), diffuse(QS, 0.08) 
    
    CYA, ALG = diffuse(CYA, 0.0002), diffuse(ALG, 0.0002)
    HET, NS, NX, DEN = diffuse(HET, 0.0004), diffuse(NS, 0.0001), diffuse(NX, 0.0001), diffuse(DEN, 0.0001)
    
    O2 += (0.45 - O2) * 0.012 * (1.0 + light)
    CO2 += (0.20 - CO2) * 0.04 * (1.0 + light)
    
    ref_decay = REF * 0.015 * temp_mod
    REF -= ref_decay; LAB += ref_decay * 0.6; CO2 += ref_decay * 0.4
    
    consensus_mod = get_triadic_consensus(pop, prev_growth)
    current_n_tax = N_TAX_BASELINE + (TE_eq * 0.08) 
    
    def get_res(idx, pops):
        other = sum(pops[j] for j in range(len(pops)) if j != idx)
        if idx in [0,1]: other -= (pops[0] if idx==1 else pops[1]) 
        return np.exp(-INTERFERENCE_K * other)

    # METABOLISM (Elastic coefficients)
    g_c = np.maximum(0.0, np.minimum(CYA * 0.20 * temp_mod * (CO2/(CO2+0.1)) * light * consensus_mod * (1.0-current_n_tax) * get_res(0, pop), CO2*0.45))
    CYA += g_c; CO2 -= g_c*2.0; O2 += g_c*0.8; LAB += g_c*0.2
    
    g_a = np.maximum(0.0, np.minimum(ALG * 0.25 * temp_mod * (CO2/(CO2+0.1)) * (NO3/(NO3+0.05)) * light * consensus_mod * (1.0-current_n_tax) * get_res(1, pop), CO2*0.45))
    ALG += g_a; CO2 -= g_a*1.5; O2 += g_a*1.0; NO3 -= g_a*0.3; LAB += g_a*0.3

    g_h = np.maximum(0.0, np.minimum(HET * 0.25 * temp_mod * (LAB/(LAB+0.1)) * (O2/(O2+0.1)) * consensus_mod * (1.0-current_n_tax) * get_res(2, pop), LAB*0.45))
    HET += g_h; LAB -= g_h*1.5; O2 -= g_h*1.5; CO2 += g_h*1.0; NH3 += g_h*0.5
    
    g_ns = np.maximum(0.0, np.minimum(NS * 0.20 * temp_mod * (NH3/(NH3+0.05)) * consensus_mod * (1.0-current_n_tax) * get_res(3, pop), NH3*0.5))
    NS += g_ns; NH3 -= g_ns*1.5; NO2 += g_ns*1.4; pH -= np.mean(g_ns)*0.012

    g_nx = np.maximum(0.0, np.minimum(NX * 0.18 * temp_mod * (NO2/(NO2+0.05)) * consensus_mod * (1.0-current_n_tax) * get_res(4, pop), NO2*0.5))
    NX += g_nx; NO2 -= g_nx*2.0; NO3 += g_nx*2.0; pH -= np.mean(g_nx)*0.008

    mask_den = (O2 < 0.28) & (NO3 > 0.01) & (LAB > 0.01)
    g_den = np.zeros_like(DEN)
    g_den[mask_den] = np.maximum(0.0, np.minimum(DEN[mask_den]*0.50*temp_mod*(NO3[mask_den]/(NO3[mask_den]+0.1))*consensus_mod*get_res(5,pop)[mask_den], NO3[mask_den]*0.6))
    DEN += g_den; NO3 -= g_den*2.5; pH += np.mean(g_den)*0.045

    current_growth = [np.mean(g) for g in [g_c, g_a, g_h, g_ns, g_nx, g_den]]

    # 4. STRUCTURAL ANCHORING
    transfer = (expit((TE_eq - SIGMOID_KNEE) * 2.5) * 0.004) + ((QS > QS_THRESHOLD) * 0.02)
    pop_list = [CYA, ALG, HET, NS, NX, DEN]
    for i in range(6):
        move = pop_list[i] * transfer
        pop_list[i] -= move; biofilm[i] += move
        decay = biofilm[i] * 0.001; biofilm[i] -= decay; REF += decay*0.8; LAB += decay*0.2
        death = pop_list[i] * 0.0015 * (1.0 + TE_eq) # Lowered base mortality
        pop_list[i] -= death; LAB += death*0.6; REF += death*0.4
    
    pop_list = [np.clip(p, 0.0, None) for p in pop_list]
    res = [np.clip(r, 0.0, None) for r in [NH3, NO2, NO3, O2, CO2, LAB, REF, QS]] 
    pH += (7.2 - pH) * 0.015 
    QS += sum(pop_list) * 0.05; QS -= QS * 0.03 
    
    res_scarcity = np.sum(np.mean(res[:7], axis=(1,2)) == 0) * 0.1
    raw_te = res_scarcity + (abs(7.2 - pH) * 0.25) + (1.0 - consensus_mod)
    TE_eq = expit((raw_te - SIGMOID_KNEE) * APERTURE)
    Hz_mean = 0.1 + (TE_eq * 5.0)
    
    return pop_list, biofilm, res, pH, TE_eq, Hz_mean, (22.0 + (4.0 * light)), current_growth

if __name__ == "__main__":
    print("--- CSN/TE PROOF OF CONCEPT (BUILD v32.2 - DYNAMIC CONSENSUS) ---")
    COLORS = np.array([[0,1,0], [0,1,1], [1,0,0], [0,0,1], [1,0,1], [1,0.5,0]]) 
    
    def seed(intensity):
        g = np.full((GRID_SIZE, GRID_SIZE), 0.01)
        for _ in range(12): g[np.random.randint(0, GRID_SIZE), np.random.randint(0, GRID_SIZE)] += intensity
        return g

    pop = [seed(2.5), seed(1.8), seed(3.5), seed(1.0), seed(1.8), seed(1.2)]
    biofilm = [np.zeros((GRID_SIZE,GRID_SIZE)) for _ in range(6)]
    res = [np.full((GRID_SIZE,GRID_SIZE),0.05), np.full((GRID_SIZE,GRID_SIZE),0.01), np.full((GRID_SIZE,GRID_SIZE),0.10), np.full((GRID_SIZE,GRID_SIZE),0.35), np.full((GRID_SIZE,GRID_SIZE),0.15), seed(0.5), np.full((GRID_SIZE,GRID_SIZE),0.05), np.zeros((GRID_SIZE,GRID_SIZE))]
    
    pH, TE_eq, Hz, prev_growth = 7.2, 0.4, 1.0, [0]*6
    history, snapshots = [], []

    for step in range(5000):
        pop, biofilm, res, pH, TE_eq, Hz, Temp, prev_growth = step_spatial_simulation(step, pop, biofilm, res, pH, TE_eq, prev_growth)
        history.append([step, *[np.sum(p) for p in pop], np.sum(biofilm), *[np.mean(r) for r in res[:7]], np.mean(res[7]), pH, TE_eq, Hz, Temp])
        
        if step in [0, 1000, 2000, 3000, 4000, 4999]:
            stack = np.stack(pop); max_idx = np.argmax(stack, axis=0); total_mass = np.sum(stack, axis=0)
            canvas = COLORS[max_idx] * np.clip((total_mass / np.percentile(total_mass, 98))**0.7, 0, 1)[..., np.newaxis]
            snapshots.append({'step': step, 'rgb': canvas, 'qs': res[7].copy(), 'lab': res[5].copy()})

    history = np.array(history)
    fig, axes = plt.subplots(4, 1, figsize=(14, 16))
    fig.suptitle("UPM: Dynamic Consensus Telemetry (v32.2)", fontsize=20)
    for i in range(6): axes[0].plot(history[:,0], history[:,i+1], label=f"Guild {i}", color=COLORS[i])
    axes[0].legend(loc='upper right'); axes[1].plot(history[:,0], history[:,11], color='green', linestyle='--')
    ax_ph = axes[1].twinx(); ax_ph.plot(history[:,0], history[:,16], color='black'); axes[2].plot(history[:,0], history[:,15], color='magenta')
    axes[2].plot(history[:,0], history[:,7]*0.1, color='darkgreen'); axes[3].plot(history[:,0], history[:,17], color='red')
    axes[3].plot(history[:,0], history[:,18], color='purple')
    plt.tight_layout(); plt.show()

    fig, axes = plt.subplots(3, len(snapshots), figsize=(18, 10))
    for idx, snap in enumerate(snapshots):
        axes[0, idx].imshow(snap['rgb']); axes[0, idx].set_title(f"Step {snap['step']}"); axes[0, idx].axis('off')
        axes[1, idx].imshow(snap['qs'], cmap='magma'); axes[1, idx].axis('off')
        axes[2, idx].imshow(snap['lab'], cmap='YlOrBr'); axes[2, idx].axis('off')
    plt.show()