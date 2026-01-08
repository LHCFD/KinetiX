/*
 * Example LBM Kernel with Chemical Reactions
 * 
 * This file demonstrates how to integrate KinetiX chemical kinetics
 * with an LBM solver in a CUDA kernel.
 */

#include "kinetix_cuda_interface.cuh"

// ============================================================================
// LBM Parameters and Constants
// ============================================================================

// D3Q19 lattice velocities
__constant__ int c[19][3] = {
    {0,0,0},
    {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1},
    {1,1,0}, {-1,-1,0}, {1,-1,0}, {-1,1,0},
    {1,0,1}, {-1,0,-1}, {1,0,-1}, {-1,0,1},
    {0,1,1}, {0,-1,-1}, {0,1,-1}, {0,-1,1}
};

__constant__ real_t w[19] = {
    1.0/3.0,
    1.0/18.0, 1.0/18.0, 1.0/18.0, 1.0/18.0, 1.0/18.0, 1.0/18.0,
    1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0,
    1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0,
    1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0
};

// ============================================================================
// LBM Helper Functions
// ============================================================================

/**
 * @brief Compute equilibrium distribution function
 */
__device__ real_t compute_feq(
    int i,
    real_t rho,
    real_t ux,
    real_t uy,
    real_t uz,
    real_t cs2
) {
    real_t cu = c[i][0] * ux + c[i][1] * uy + c[i][2] * uz;
    real_t usqr = ux * ux + uy * uy + uz * uz;
    return w[i] * rho * (1.0 + cu / cs2 + 0.5 * cu * cu / (cs2 * cs2) - 0.5 * usqr / cs2);
}

// ============================================================================
// Combined LBM + Chemistry Kernel
// ============================================================================

/**
 * @brief LBM collision operator with chemical reactions
 * 
 * This kernel performs:
 * 1. LBM collision step
 * 2. Chemical kinetics update
 * 3. Temperature update based on heat release
 * 
 * @param f Distribution functions [n_cells * 19]
 * @param f_new Updated distribution functions [n_cells * 19]
 * @param temperature Temperature field [K] [n_cells]
 * @param species Species mass fractions [n_cells * NUM_SPECIES]
 * @param nx, ny, nz Grid dimensions
 * @param tau LBM relaxation time
 * @param dt Physical time step [s]
 * @param cs2 Square of speed of sound in lattice units
 */
__global__ void lbm_collision_with_reaction_kernel(
    real_t* f,
    real_t* f_new,
    real_t* temperature,
    real_t* species,
    int nx, int ny, int nz,
    real_t tau,
    real_t dt,
    real_t cs2
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (idx >= nx || idy >= ny || idz >= nz) return;
    
    int gid = idx + idy * nx + idz * nx * ny;
    
    // ========================================================================
    // Step 1: LBM Collision
    // ========================================================================
    
    // Compute macroscopic quantities
    real_t rho = 0.0;
    real_t ux = 0.0, uy = 0.0, uz = 0.0;
    
    for (int i = 0; i < 19; i++) {
        int fid = gid * 19 + i;
        rho += f[fid];
        ux += c[i][0] * f[fid];
        uy += c[i][1] * f[fid];
        uz += c[i][2] * f[fid];
    }
    
    if (rho > 1e-10) {
        ux /= rho;
        uy /= rho;
        uz /= rho;
    }
    
    // BGK collision
    real_t omega_lbm = 1.0 / tau;
    for (int i = 0; i < 19; i++) {
        int fid = gid * 19 + i;
        real_t feq = compute_feq(i, rho, ux, uy, uz, cs2);
        f_new[fid] = f[fid] - omega_lbm * (f[fid] - feq);
    }
    
    // ========================================================================
    // Step 2: Extract Chemical State
    // ========================================================================
    
    real_t T = temperature[gid];
    real_t Y[NUM_SPECIES];
    
    // Load species mass fractions
    for (int k = 0; k < NUM_SPECIES; k++) {
        Y[k] = species[gid * NUM_SPECIES + k];
    }
    
    // Ensure physical bounds
    clamp_mass_fractions(Y);
    
    // ========================================================================
    // Step 3: Compute Chemical Reaction Rates
    // ========================================================================
    
    real_t omega_species[NUM_SPECIES];
    compute_species_production_rates_device(T, rho, Y, omega_species);
    
    // ========================================================================
    // Step 4: Update Species Mass Fractions
    // ========================================================================
    
    real_t rho_chem = rho;  // Assuming density is in kg/m^3
    if (rho_chem < 1e-10) rho_chem = 1.0;
    
    for (int k = 0; k < NUM_SPECIES; k++) {
        // Explicit Euler integration for species
        real_t dY = omega_species[k] * dt / rho_chem;
        Y[k] += dY;
    }
    
    // Re-clamp and normalize
    clamp_mass_fractions(Y);
    
    // Store updated species
    for (int k = 0; k < NUM_SPECIES; k++) {
        species[gid * NUM_SPECIES + k] = Y[k];
    }
    
    // ========================================================================
    // Step 5: Update Temperature (Energy Equation)
    // ========================================================================
    
    // Compute heat release rate
    real_t h[NUM_SPECIES];
    compute_enthalpy_RT_device(T, h);
    
    const real_t R_universal = 8314.4621;  // J/(kmol·K)
    real_t Q_dot = 0.0;
    
    for (int k = 0; k < NUM_SPECIES; k++) {
        // Placeholder molecular weight - should come from mech.h
        real_t W_k = 28.97;  // kg/kmol
        real_t h_k = h[k] * R_universal / W_k * T;  // J/kg
        Q_dot -= omega_species[k] * h_k;  // Heat release [W/m^3]
    }
    
    // Compute mixture heat capacity
    real_t cp[NUM_SPECIES];
    compute_heat_capacity_R_device(T, cp);
    
    real_t cp_mix = 0.0;
    for (int k = 0; k < NUM_SPECIES; k++) {
        real_t W_k = 28.97;
        cp_mix += Y[k] * cp[k] * R_universal / W_k;
    }
    
    // Update temperature
    if (cp_mix > 1e-10 && rho_chem > 1e-10) {
        real_t dT = Q_dot * dt / (rho_chem * cp_mix);
        T += dT;
    }
    
    // Clamp temperature to physical bounds
    if (T < 200.0) T = 200.0;
    if (T > 5000.0) T = 5000.0;
    
    temperature[gid] = T;
}

/**
 * @brief LBM streaming step
 */
__global__ void lbm_streaming_kernel(
    real_t* f,
    real_t* f_new,
    int nx, int ny, int nz
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (idx >= nx || idy >= ny || idz >= nz) return;
    
    int gid = idx + idy * nx + idz * nx * ny;
    
    // Stream all directions
    for (int i = 0; i < 19; i++) {
        int idx_new = idx + c[i][0];
        int idy_new = idy + c[i][1];
        int idz_new = idz + c[i][2];
        
        // Periodic boundary conditions
        if (idx_new < 0) idx_new += nx;
        if (idx_new >= nx) idx_new -= nx;
        if (idy_new < 0) idy_new += ny;
        if (idy_new >= ny) idy_new -= ny;
        if (idz_new < 0) idz_new += nz;
        if (idz_new >= nz) idz_new -= nz;
        
        int gid_new = idx_new + idy_new * nx + idz_new * nx * ny;
        
        f[gid_new * 19 + i] = f_new[gid * 19 + i];
    }
}

// ============================================================================
// Kernel Launcher Functions
// ============================================================================

/**
 * @brief Launch LBM collision with chemistry
 */
extern "C" void launch_lbm_collision_with_chemistry(
    real_t* d_f,
    real_t* d_f_new,
    real_t* d_temperature,
    real_t* d_species,
    int nx, int ny, int nz,
    real_t tau,
    real_t dt,
    real_t cs2,
    dim3 blockSize,
    dim3 gridSize
) {
    lbm_collision_with_reaction_kernel<<<gridSize, blockSize>>>(
        d_f, d_f_new, d_temperature, d_species,
        nx, ny, nz, tau, dt, cs2
    );
    CUDA_CHECK_LAST_ERROR();
}

/**
 * @brief Launch LBM streaming
 */
extern "C" void launch_lbm_streaming(
    real_t* d_f,
    real_t* d_f_new,
    int nx, int ny, int nz,
    dim3 blockSize,
    dim3 gridSize
) {
    lbm_streaming_kernel<<<gridSize, blockSize>>>(
        d_f, d_f_new, nx, ny, nz
    );
    CUDA_CHECK_LAST_ERROR();
}
