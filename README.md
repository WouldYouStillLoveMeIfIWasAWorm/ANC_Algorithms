# WORK IN PROGRESS

# Real-Time Active Noise Cancellation & Adaptive Hearing Protection (FxKalman ANC)

A causal, broadband **Active Noise Cancellation (ANC)** and **Adaptive Hearing Protection (AHP)** engine formulated using a **Filtered-x Kalman Filter**, prototyped and benchmarked against Leaky Normalized FxLMS in MATLAB, and ported to stack-allocated, SIMD-aligned C++ 

This will require the Eigen library to work on your system! Download "eigen-easter", copy "Eigen" to your working directory. 
Optimised execution commands vary from system to system, my SIMD commands may not work for everyone. 

## Repository Structure

```text
ANC_Algorithms/
├── ANC_in_MTL/
│   ├── FxLMSTakesActualAudio.m   # Leaky Normalized FxLMS baseline with realistic audio mixing
│   └── KalmanAHP.m               # Filtered-x Kalman ANC & adaptive hearing protection prototype
└── ANC_using_Cpp/
    ├── KalmanANC.cpp             # Stack-allocated Eigen C++ real-time DSP engine (24 kHz)
    └── OutputsSeenInMATLAB.m     # MATLAB script for inspecting and plotting C++ engine outputs

