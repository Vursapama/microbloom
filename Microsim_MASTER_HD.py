import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from scipy.special import expit

# --- CSN+TE V34.0: STUDIO RENDER ENGINE (LOCKED PHYSICS) ---

# --- High-Res Studio Plotting Settings ---
plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'lines.linewidth': 2.5,
    'legend.fontsize': 10
})

GRID_SIZE = 50
AGENT_NAMES = ["CYANO", "ALGAE", "HET", "NITROSO", "NITOX", "DENITRO"]
COLORS = np.array([[0,1,0], [0,1,1], [1,0,0], [0,0,1], [1,0,1], [1,0.5,0]]) 

N_TAX_BASELINE = 0.08           
CONSENSUS_ANCHOR = 2.0          
SIGMOID_KNEE = 0.65             
APERTURE = 1.50                 
QS_THRESHOLD = 1.5              
INTERFERENCE_K = 0.75            

V_X, V_Y = 1, 0 
FLOW_FREQ = 25

KERNEL = np.array([[0.05, 0.2, 0.05], [0.2, -1.0, 0.2], [0.05, 0.2, 0.05]])

def diffuse(grid, rate):
    return grid + rate * convolve2d(grid, KERNEL, mode='same', boundary='wrap')

def advect_smooth(grid, vx, vy):
    return diffuse(np.roll(np.roll(grid, vx, axis=1), vy, axis=0), 0.02)

def get_triadic_consensus(pop_grids, growth_rates):
    total_pop = sum(np.sum(p) for p in pop_grids) + 1e-6
    shares = np.array([np.sum(pop_grids[0]+pop_grids[1]), np.sum(pop_grids[2]), np.sum(pop_grids[3]+pop_grids[4]+pop_grids[5])]) / total_pop
    variance = np.sum((shares - 1/3)**2)
    metabolic_strain = abs((growth_rates[0]+growth_rates[1]) - (growth_rates[3]+growth_rates[4])) * 1.5
    return np.clip(1.0 - (variance * CONSENSUS_ANCHOR) - metabolic_strain, 0.1, 1.0)

def step_spatial_simulation(step, pop, biofilm, res, pH, TE_eq, prev_growth):
    # PHYSICS ENGINE LOCKED: IDENTICAL TO v33.9
    NH3, NO2, NO3, O2, CO2, LAB, REF, QS = res
    CYA, ALG, HET, NS, NX, DEN = pop
    
    light = max(0.1, 0.5 + 0.5 * np.sin(step / 100.0)) 
    temp = 22.0 + (4.0 * light)
    temp_mod = temp / 24.0 
    
    if step % FLOW_FREQ == 0:
        for i in range(len(res)): res[i] = advect_smooth(res[i], V_X, V_Y)

    O2, CO2 = diffuse(O2, 0.08), diffuse(CO2, 0.2)
    NH3, NO2, NO3 = diffuse(NH3, 0.05), diffuse(NO2, 0.05), diffuse(NO3, 0.05)
    LAB, REF, QS = diffuse(LAB, 0.02), diffuse(REF, 0.01), diffuse(QS, 0.08) 
    
    CYA, ALG = diffuse(CYA, 0.0002), diffuse(ALG, 0.0002)
    HET, NS, NX, DEN = diffuse(HET, 0.0004), diffuse(NS, 0.0001), diffuse(NX, 0.0001), diffuse(DEN, 0.0001)
    
    O2 += (0.50 - O2) * 0.020 * (1.0 + light)
    CO2 += (0.30 - CO2) * 0.050 * (1.0 + light)
    
    hydrolysis = HET * 0.005 * (REF / (REF + 0.1))
    REF -= hydrolysis; LAB += hydrolysis * 0.9; CO2 += hydrolysis * 0.1

    ref_decay = REF * 0.010 * temp_mod
    REF -= ref_decay; LAB += ref_decay * 0.7; CO2 += ref_decay * 0.3
    
    consensus_mod = get_triadic_consensus(pop, prev_growth)
    current_n_tax = N_TAX_BASELINE + (TE_eq * 0.12) 
    
    def get_res(idx, pops):
        masses = []
        for j, p in enumerate(pops):
            if j == idx: continue
            m = p * 0.5 if j in [0, 1] else p
            masses.append(m)
        return np.exp(-INTERFERENCE_K * sum(masses))

    n_source = NH3 + NO3
    g_c = np.maximum(0.0, np.minimum(CYA * 0.18 * temp_mod * (CO2/(CO2+0.1)) * light * consensus_mod * (1.0-current_n_tax) * get_res(0, pop), CO2*0.4))
    CYA += g_c; CO2 -= g_c*2.0; O2 += g_c*0.8; NH3 -= g_c*0.05; LAB += g_c*0.2
    
    g_a = np.maximum(0.0, np.minimum(ALG * 0.38 * temp_mod * (CO2/(CO2+0.1)) * (n_source/(n_source+0.015)) * (light**1.2) * consensus_mod * (1.0-current_n_tax) * get_res(1, pop), CO2*0.4))
    ALG += g_a; CO2 -= g_a*1.5; O2 += g_a*1.0; NO3 -= g_a*0.2; NH3 -= g_a*0.2; LAB += g_a*0.3

    g_h = np.maximum(0.0, np.minimum(HET * 0.45 * temp_mod * (LAB/(LAB+0.05)) * (O2/(O2+0.1)) * consensus_mod * (1.0-current_n_tax) * get_res(2, pop), LAB*0.6))
    HET += g_h; LAB -= g_h*3.5; O2 -= g_h*2.2; CO2 += g_h*2.0; NH3 += g_h*0.8
    
    het_starve = HET * 0.02 * (LAB < 0.02) 
    HET -= het_starve; REF += het_starve * 0.8
    
    g_ns = np.maximum(0.0, np.minimum(NS * 0.25 * temp_mod * (NH3/(NH3+0.05)) * consensus_mod * (1.0-current_n_tax) * get_res(3, pop), NH3*0.5))
    NS += g_ns; NH3 -= g_ns*1.5; NO2 += g_ns*1.4; pH -= np.mean(g_ns)*0.015
    
    g_nx = np.maximum(0.0, np.minimum(NX * 0.22 * temp_mod * (NO2/(NO2+0.05)) * consensus_mod * (1.0-current_n_tax) * get_res(4, pop), NO2*0.5))
    NX += g_nx; NO2 -= g_nx*2.0; NO3 += g_nx*2.0; pH -= np.mean(g_nx)*0.01
    
    mask_den = (O2 < 0.65) & (NO3 > 0.005) & (LAB > 0.002) 
    g_den = np.zeros_like(DEN)
    g_den[mask_den] = np.maximum(0.0, np.minimum(DEN[mask_den]*0.60*temp_mod*(NO3[mask_den]/(NO3[mask_den]+0.1))*consensus_mod*get_res(5,pop)[mask_den], NO3[mask_den]*0.6))
    DEN += g_den; NO3 -= g_den*2.5; LAB -= g_den*0.8; pH += np.mean(g_den)*0.04
    
    CYA = np.maximum(CYA, biofilm[0] * 0.05 + 0.001)
    ALG = np.maximum(ALG, biofilm[1] * 0.05 + 0.001)
    HET = np.maximum(HET, biofilm[2] * 0.05 + 0.001)
    NS  = np.maximum(NS,  biofilm[3] * 0.05 + 0.001)
    NX  = np.maximum(NX,  biofilm[4] * 0.05 + 0.001)
    DEN = np.maximum(DEN, biofilm[5] * 0.05 + 0.001)
    
    pop_list = [CYA, ALG, HET, NS, NX, DEN]
    current_growth = [np.mean(g) for g in [g_c, g_a, g_h, g_ns, g_nx, g_den]]
    
    transfer = (expit((TE_eq - SIGMOID_KNEE) * 2.5) * 0.005) + ((QS > QS_THRESHOLD) * 0.02)
    for i in range(6):
        move = pop_list[i] * transfer
        pop_list[i] -= move; biofilm[i] += move
        decay = biofilm[i] * 0.001; biofilm[i] -= decay; REF += decay*0.8; LAB += decay*0.2
        death = pop_list[i] * 0.001 * (1.0 + TE_eq)
        pop_list[i] -= death; LAB += death*0.6; REF += death*0.4
    
    pop_list = [np.clip(p, 0.0, None) for p in pop_list]
    QS += sum(pop_list) * 0.9; QS -= QS * 0.04 
    res = [np.clip(r, 0.0, None) for r in [NH3, NO2, NO3, O2, CO2, LAB, REF, QS]] 
    pH += (7.2 - pH) * 0.01 
    
    raw_te = (np.sum(np.mean(res[:7], axis=(1,2)) == 0) * 0.1) + (abs(7.2 - pH) * 0.25) + (1.0 - consensus_mod)
    TE_eq = expit((raw_te - SIGMOID_KNEE) * APERTURE)
    Hz_mean = 0.1 + (TE_eq * 5.0)
    
    return pop_list, biofilm, res, pH, TE_eq, Hz_mean, temp, current_growth

if __name__ == "__main__":
    print("--- CSN/TE PROFESSIONAL DIAGNOSTIC ENGINE (BUILD v34.0: HIGH-RES EXPORT) ---\n")
    
    # Create the export directory
    export_dir = "UPM_HighRes_Exports"
    os.makedirs(export_dir, exist_ok=True)
    print(f"Directory created for High-Res renders: /{export_dir}/\n")

    def seed(intensity):
        g = np.full((GRID_SIZE, GRID_SIZE), 0.001) + np.random.rand(GRID_SIZE, GRID_SIZE) * 0.005
        for _ in range(20): g[np.random.randint(0, GRID_SIZE), np.random.randint(0, GRID_SIZE)] += intensity
        return g

    pop = [seed(2.0), seed(2.0), seed(3.0), seed(1.0), seed(1.5), seed(1.5)]
    biofilm = [np.zeros((GRID_SIZE,GRID_SIZE)) for _ in range(6)]
    res = [np.full((GRID_SIZE,GRID_SIZE),0.05), np.full((GRID_SIZE,GRID_SIZE),0.01), np.full((GRID_SIZE,GRID_SIZE),0.10), np.full((GRID_SIZE,GRID_SIZE),0.35), np.full((GRID_SIZE,GRID_SIZE),0.15), seed(0.5), np.full((GRID_SIZE,GRID_SIZE),0.05), np.zeros((GRID_SIZE,GRID_SIZE))]
    
    pH, TE_eq, Hz, prev_growth = 7.2, 0.4, 1.0, [0]*6
    history, snapshots = [], []
    capture_points = [0, 1000, 2000, 3000, 4000, 4999]

    for step in range(5000):
        pop, biofilm, res, pH, TE_eq, Hz, Temp, prev_growth = step_spatial_simulation(step, pop, biofilm, res, pH, TE_eq, prev_growth)
        sums = [np.sum(p) for p in pop]; means = [np.mean(r) for r in res]
        history.append([step, *sums, np.sum(biofilm), *means[:7], means[7], pH, TE_eq, Hz, Temp])
        
        if step in capture_points:
            print(f"Step: {step}")
            print(f"Pops -> CYA: {sums[0]:.1f}, ALG: {sums[1]:.1f}, HET: {sums[2]:.1f}, NS: {sums[3]:.1f}, NX: {sums[4]:.1f}, DEN: {sums[5]:.1f}")
            print(f"Chem -> O2: {means[3]:.3f}, CO2: {means[4]:.3f}, NH3: {means[0]:.3f}, NO2: {means[1]:.3f}, NO3: {means[2]:.3f}, LAB: {means[5]:.3f}, REF: {means[6]:.3f}, pH: {pH:.3f}")
            print(f"UPM  -> TE: {TE_eq:.3f}, Hz: {Hz:.2f}, QS: {means[7]:.3f}, Biofilm: {np.sum(biofilm):.1f}, Temp: {Temp:.1f}C\n")

            stack = np.stack(pop)
            total_mass = np.sum(stack, axis=0) + 1e-5
            weights = stack**1.5 / (np.sum(stack**1.5, axis=0) + 1e-5)
            canvas = sum(weights[i][..., np.newaxis] * COLORS[i] for i in range(6))
            exposure = np.clip(total_mass / (np.percentile(total_mass, 99) + 1e-5), 0, 1)**0.8
            canvas = canvas * exposure[..., np.newaxis]
            
            o2_vals = res[3].copy()
            o2_norm = (o2_vals - np.percentile(o2_vals, 2)) / (np.percentile(o2_vals, 98) - np.percentile(o2_vals, 2) + 1e-5)
            lab_norm = res[5].copy() / (np.max(res[5]) + 1e-5)
            
            sum_biofilm_grid = np.sum(biofilm, axis=0)
            bio_norm = sum_biofilm_grid / (np.max(sum_biofilm_grid) + 1e-5)
            
            snapshots.append({
                'step': step, 
                'rgb': canvas, 
                'bio_norm': bio_norm, 
                'o2_norm': np.clip(o2_norm, 0, 1), 
                'lab_norm': lab_norm
            })

    history = np.array(history)
    
    # --- RENDER FIGURE 1: TELEMETRY ---
    fig1, axes1 = plt.subplots(4, 1, figsize=(14, 18))
    fig1.suptitle("UPM Spatial Framework: Global Ecological Diagnostics", fontsize=22, fontweight='bold', y=0.98)
    for i in range(6): axes1[0].plot(history[:,0], history[:,i+1], label=AGENT_NAMES[i], color=COLORS[i])
    axes1[0].set_title("Total Biomass (Somethingness)"); axes1[0].legend(loc='upper left'); axes1[0].grid(True, alpha=0.3)
    axes1[1].plot(history[:,0], history[:,11], color='green', label="Nitrate", linestyle='--')
    axes1[1].plot(history[:,0], history[:,14], color='brown', label="Labile Carbon")
    ax_ph = axes1[1].twinx(); ax_ph.plot(history[:,0], history[:,16], color='black', label="pH Balance")
    axes1[1].set_title("Nutrient Exchange & pH"); axes1[1].legend(loc='upper left'); ax_ph.legend(loc='upper right'); axes1[1].grid(True, alpha=0.3)
    axes1[2].plot(history[:,0], history[:,7]*0.1, color='darkgreen', label="Biofilm Mass (Scaled)")
    ax_qs = axes1[2].twinx(); ax_qs.plot(history[:,0], history[:,15], color='magenta', label="Quorum Signal (QS)")
    axes1[2].set_title("Structural Consensus"); axes1[2].legend(loc='upper left'); ax_qs.legend(loc='upper right'); axes1[2].grid(True, alpha=0.3)
    axes1[3].plot(history[:,0], history[:,17], color='red', label="Tension Energy (TE)")
    axes1[3].plot(history[:,0], history[:,18], color='purple', label="Harmonic Hz", linestyle='-.')
    axes1[3].set_title("Force & Frequency Pulse"); axes1[3].legend(loc='upper left'); axes1[3].grid(True, alpha=0.3)
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    
    # Save HQ Telemetry Image
    telemetry_path = f"{export_dir}/Figure_1_Telemetry_HQ.png"
    plt.savefig(telemetry_path, bbox_inches='tight')
    print(f"Saved High-Res Render: {telemetry_path}")
    plt.show()

    # --- RENDER FIGURE 2: SPATIAL MATRICES ---
    fig2, axes2 = plt.subplots(4, len(snapshots), figsize=(20, 16))
    fig2.suptitle("Spatial Evolution of Independent Agents (v34.0 High-Res)", fontsize=24, fontweight='bold', y=0.98)
    for idx, snap in enumerate(snapshots):
        axes2[0, idx].imshow(snap['rgb']); axes2[0, idx].set_title(f"Step {snap['step']}\nDominance", fontsize=14); axes2[0, idx].axis('off')
        axes2[1, idx].imshow(snap['bio_norm'], cmap='YlGn', vmin=0, vmax=1); axes2[1, idx].set_title("Biofilm Mat", fontsize=14); axes2[1, idx].axis('off')
        axes2[2, idx].imshow(snap['o2_norm'], cmap='GnBu_r', vmin=0, vmax=1); axes2[2, idx].set_title("Oxygen Field", fontsize=14); axes2[2, idx].axis('off')
        axes2[3, idx].imshow(snap['lab_norm'], cmap='YlOrBr', vmin=0, vmax=1); axes2[3, idx].set_title("Carbon Load", fontsize=14); axes2[3, idx].axis('off')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save HQ Spatial Image
    spatial_path = f"{export_dir}/Figure_2_Spatial_HQ.png"
    plt.savefig(spatial_path, bbox_inches='tight')
    print(f"Saved High-Res Render: {spatial_path}")
    plt.show()
    print("\n--- SIMULATION & RENDERING COMPLETE ---")