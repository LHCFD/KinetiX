/*
 * Main Example Program
 * 
 * Demonstrates integration of KinetiX chemical kinetics with LBM solver
 */

#include "kinetix_cuda_interface.cuh"
#include <iostream>
#include <vector>
#include <cmath>

// External kernel launchers
extern "C" {
    void launch_lbm_collision_with_chemistry(
        real_t* d_f, real_t* d_f_new,
        real_t* d_temperature, real_t* d_species,
        int nx, int ny, int nz,
        real_t tau, real_t dt, real_t cs2,
        dim3 blockSize, dim3 gridSize
    );
    
    void launch_lbm_streaming(
        real_t* d_f, real_t* d_f_new,
        int nx, int ny, int nz,
        dim3 blockSize, dim3 gridSize
    );
}

// ============================================================================
// Initialization Functions
// ============================================================================

void initialize_lbm_fields(
    std::vector<real_t>& f,
    std::vector<real_t>& temperature,
    std::vector<real_t>& species,
    int nx, int ny, int nz
) {
    int n_cells = nx * ny * nz;
    
    // Initialize distribution functions (equilibrium)
    real_t rho0 = 1.0;
    for (int i = 0; i < n_cells * 19; i++) {
        f[i] = rho0 / 19.0;  // Simple uniform initialization
    }
    
    // Initialize temperature field (hot spot in center)
    for (int iz = 0; iz < nz; iz++) {
        for (int iy = 0; iy < ny; iy++) {
            for (int ix = 0; ix < nx; ix++) {
                int gid = ix + iy * nx + iz * nx * ny;
                
                real_t x = (ix - nx/2.0) / (real_t)nx;
                real_t y = (iy - ny/2.0) / (real_t)ny;
                real_t z = (iz - nz/2.0) / (real_t)nz;
                real_t r = sqrt(x*x + y*y + z*z);
                
                // Hot spot in center
                if (r < 0.2) {
                    temperature[gid] = 2000.0;  // K
                } else {
                    temperature[gid] = 300.0;   // K
                }
            }
        }
    }
    
    // Initialize species mass fractions
    // Simplified: stoichiometric CH4/air mixture in hot spot, air elsewhere
    for (int gid = 0; gid < n_cells; gid++) {
        real_t T = temperature[gid];
        
        if (T > 1000.0) {
            // Fuel-air mixture in hot region
            species[gid * NUM_SPECIES + 0] = 0.055;  // CH4
            species[gid * NUM_SPECIES + 1] = 0.220;  // O2
            species[gid * NUM_SPECIES + 2] = 0.725;  // N2
            // Rest are zero
            for (int k = 3; k < NUM_SPECIES; k++) {
                species[gid * NUM_SPECIES + k] = 0.0;
            }
        } else {
            // Air in cold region
            species[gid * NUM_SPECIES + 0] = 0.0;    // CH4
            species[gid * NUM_SPECIES + 1] = 0.233;  // O2
            species[gid * NUM_SPECIES + 2] = 0.767;  // N2
            for (int k = 3; k < NUM_SPECIES; k++) {
                species[gid * NUM_SPECIES + k] = 0.0;
            }
        }
    }
}

// ============================================================================
// Output Functions
// ============================================================================

void output_statistics(
    const std::vector<real_t>& temperature,
    const std::vector<real_t>& species,
    int n_cells,
    int step
) {
    real_t T_min = 1e10, T_max = -1e10, T_avg = 0.0;
    real_t Y_fuel_max = 0.0;
    
    for (int i = 0; i < n_cells; i++) {
        real_t T = temperature[i];
        T_min = fmin(T_min, T);
        T_max = fmax(T_max, T);
        T_avg += T;
        
        real_t Y_fuel = species[i * NUM_SPECIES + 0];
        Y_fuel_max = fmax(Y_fuel_max, Y_fuel);
    }
    T_avg /= n_cells;
    
    std::cout << "Step " << step << ": "
              << "T_min=" << T_min << " K, "
              << "T_max=" << T_max << " K, "
              << "T_avg=" << T_avg << " K, "
              << "Y_fuel_max=" << Y_fuel_max << std::endl;
}

// ============================================================================
// Main Function
// ============================================================================

int main(int argc, char** argv) {
    std::cout << "KinetiX + LBM Integration Example" << std::endl;
    std::cout << "==================================" << std::endl;
    
    // ========================================================================
    // Simulation Parameters
    // ========================================================================
    
    const int nx = 64;
    const int ny = 64;
    const int nz = 64;
    const int n_cells = nx * ny * nz;
    const int n_steps = 100;
    const int output_interval = 10;
    
    // LBM parameters
    const real_t tau = 1.0;
    const real_t cs2 = 1.0/3.0;
    
    // Physical parameters
    const real_t dt_physical = 1e-6;  // seconds
    
    std::cout << "Grid: " << nx << " x " << ny << " x " << nz << std::endl;
    std::cout << "Cells: " << n_cells << std::endl;
    std::cout << "Species: " << NUM_SPECIES << std::endl;
    std::cout << "Time step: " << dt_physical << " s" << std::endl;
    
    // ========================================================================
    // Allocate Host Memory
    // ========================================================================
    
    std::vector<real_t> h_f(n_cells * 19);
    std::vector<real_t> h_f_new(n_cells * 19);
    std::vector<real_t> h_temperature(n_cells);
    std::vector<real_t> h_species(n_cells * NUM_SPECIES);
    
    std::cout << "Initializing fields..." << std::endl;
    initialize_lbm_fields(h_f, h_temperature, h_species, nx, ny, nz);
    
    // ========================================================================
    // Allocate Device Memory
    // ========================================================================
    
    std::cout << "Allocating device memory..." << std::endl;
    
    real_t *d_f, *d_f_new, *d_temperature, *d_species;
    
    CUDA_CHECK(cudaMalloc(&d_f, n_cells * 19 * sizeof(real_t)));
    CUDA_CHECK(cudaMalloc(&d_f_new, n_cells * 19 * sizeof(real_t)));
    CUDA_CHECK(cudaMalloc(&d_temperature, n_cells * sizeof(real_t)));
    CUDA_CHECK(cudaMalloc(&d_species, n_cells * NUM_SPECIES * sizeof(real_t)));
    
    // Copy to device
    std::cout << "Copying data to device..." << std::endl;
    CUDA_CHECK(cudaMemcpy(d_f, h_f.data(), n_cells * 19 * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_temperature, h_temperature.data(), n_cells * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_species, h_species.data(), n_cells * NUM_SPECIES * sizeof(real_t), cudaMemcpyHostToDevice));
    
    // ========================================================================
    // Configure Kernel Launch Parameters
    // ========================================================================
    
    dim3 blockSize(8, 8, 8);  // 512 threads per block
    dim3 gridSize(
        (nx + blockSize.x - 1) / blockSize.x,
        (ny + blockSize.y - 1) / blockSize.y,
        (nz + blockSize.z - 1) / blockSize.z
    );
    
    std::cout << "Block size: " << blockSize.x << " x " << blockSize.y << " x " << blockSize.z << std::endl;
    std::cout << "Grid size: " << gridSize.x << " x " << gridSize.y << " x " << gridSize.z << std::endl;
    
    // ========================================================================
    // Time Stepping Loop
    // ========================================================================
    
    std::cout << "\nStarting simulation..." << std::endl;
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    
    for (int step = 0; step < n_steps; step++) {
        // Collision with chemistry
        launch_lbm_collision_with_chemistry(
            d_f, d_f_new, d_temperature, d_species,
            nx, ny, nz, tau, dt_physical, cs2,
            blockSize, gridSize
        );
        
        // Streaming
        launch_lbm_streaming(
            d_f, d_f_new, nx, ny, nz,
            blockSize, gridSize
        );
        
        // Output statistics
        if (step % output_interval == 0) {
            CUDA_CHECK(cudaMemcpy(h_temperature.data(), d_temperature, 
                                 n_cells * sizeof(real_t), 
                                 cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_species.data(), d_species, 
                                 n_cells * NUM_SPECIES * sizeof(real_t), 
                                 cudaMemcpyDeviceToHost));
            
            output_statistics(h_temperature, h_species, n_cells, step);
        }
    }
    
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    std::cout << "\nSimulation completed!" << std::endl;
    std::cout << "Total time: " << milliseconds / 1000.0 << " seconds" << std::endl;
    std::cout << "Time per step: " << milliseconds / n_steps << " ms" << std::endl;
    std::cout << "Cell updates per second: " << (long long)n_cells * n_steps / (milliseconds / 1000.0) << std::endl;
    
    // ========================================================================
    // Cleanup
    // ========================================================================
    
    CUDA_CHECK(cudaFree(d_f));
    CUDA_CHECK(cudaFree(d_f_new));
    CUDA_CHECK(cudaFree(d_temperature));
    CUDA_CHECK(cudaFree(d_species));
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    std::cout << "\nExample completed successfully!" << std::endl;
    
    return 0;
}
