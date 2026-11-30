#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <algorithm>
#include <numbers>
#include <Eigen/Dense>
#include <filesystem>

// ============================================================================
//  PARAMETRIC EIGEN TYPE ALIASES (Fixed-size Stack Allocation)
// ============================================================================
template <int Size>
using RowVecF = Eigen::RowVector<float, Size>;

template <int Size>
using ColVecF = Eigen::Vector<float, Size>;

template <int Size>
using SquareMatF = Eigen::Matrix<float, Size, Size>;

using namespace std;
using namespace std::chrono;

// Helper function to apply FIR filter for plant setup
template <int Size>
RowVecF<Size> apply_fir_filter(const Eigen::RowVectorXf& b, const RowVecF<Size>& x) {
    RowVecF<Size> y = RowVecF<Size>::Zero();
    for (int n = 0; n < Size; ++n) {
        for (int k = 0; k < b.size(); ++k) {
            if (n - k >= 0) {
                y(n) += b(k) * x(n - k);
            }
        }
    }
    return y;
}

// Ingests new sample into circular buffer and unwraps history into a SIMD-aligned linear vector
template <int Size>
inline void update_and_unwrap(RowVecF<Size>& circ_buf, RowVecF<Size>& lin_buf, int n, float new_val) {
    constexpr int mask = Size - 1;
    const int head = n & mask;

    circ_buf[head] = new_val;

    for (int i = 0; i < Size; ++i) {
        // Adding + Size handles negative index wrapping safely across all C++ compilers
        lin_buf[i] = circ_buf[(head - i + Size) & mask];
    }
}

int main() {
    // ========================================================================
    //  1. HARDWARE CONFIGURATION & FILTER SIZES
    // ========================================================================
    const int fs = 48000;              // Audio Sampling Rate (Hz)
    const float duration_sec = 10.0f;  // Simulation duration
    const int N = static_cast<int>(fs * duration_sec);

    constexpr int L_w = 64;  // Adaptive Filter Length (Power of 2)
    constexpr int L_p = 32;  // Primary Path Length (Power of 2)
    constexpr int L_s = 32;  // Secondary Path Length (Power of 2)

    const float pi = std::numbers::pi_v<float>;

    // ========================================================================
    //  2. PHYSICAL PLANT INITIALIZATION
    // ========================================================================
    const int delay_p1 = 10;
    const int delay_p2 = 13;
    const int delay_s  = 3;

    // --- Primary Path P(z) ---
    RowVecF<L_p> p1 = RowVecF<L_p>::Zero();
    for (int i = delay_p1, n = 1; i < L_p; ++i, ++n) {
        p1(i) = 0.2f * exp(-0.2f * n) * sin(0.1f * pi * n);
    }
    RowVecF<L_p> p2 = RowVecF<L_p>::Zero();
    for (int i = delay_p2, n = 1; i < L_p; ++i, ++n) {
        p2(i) = 0.2f * exp(-0.1f * n) * sin(0.2f * pi * n);
    }
    Eigen::RowVectorXf b_p(3); b_p << 0.4f, 0.9f, 0.4f;
    p1 = apply_fir_filter(b_p, p1);
    p2 = apply_fir_filter(b_p, p2);

    // --- Secondary Path S(z) ---
    RowVecF<L_s> s1 = RowVecF<L_s>::Zero();
    for (int i = delay_s, n = 1; i < L_s; ++i, ++n) {
        s1(i) = 0.15f * exp(-0.2f * n);
    }
    for (int i = delay_s + 7, n = 1; i < L_s; ++i, ++n) {
        s1(i) -= 0.05f * exp(-0.2f * n);
    }

    RowVecF<L_s> s2 = RowVecF<L_s>::Zero();
    for (int i = 0; i < L_s; ++i) {
        s2(i) = s1(i) * (1.0f + 0.3f * sin(pi * (i + 1.0f) / L_s));
    }

    Eigen::RowVectorXf b_s(2); b_s << 0.7f, 0.7f;
    s1 = apply_fir_filter(b_s, s1);
    s2 = apply_fir_filter(b_s, s2);

    // Factory secondary path estimate (Initial offline calibration)
    RowVecF<L_s> s_est = 2.0f * s1 - s2;

    // ========================================================================
    //  3. SYNTHETIC INPUT SIGNALS GENERATION (Heap Allocated Streams)
    // ========================================================================
    vector<float> x_ext(N, 0.0f);
    vector<float> comm_msg(N, 0.0f);

    float midpoint = N / 2.0f;
    float spread = midpoint / 2.0f;

    for (int n = 0; n < N; ++n) {
        // Comms Audio: Orthogonal multi-frequency target stream (500 Hz - 4 kHz)
        comm_msg[n] = 0.2f * sin(2.0f * pi * 500.0f * n / fs - pi/2) + 
                      0.3f * sin(2.0f * pi * 1000.0f * n / fs - pi/4) +
                      0.3f * sin(2.0f * pi * 2000.0f * n / fs + pi/4) +
                      0.2f * sin(2.0f * pi * 4000.0f * n / fs + pi/2);

        // External Noise: Swelling noise harmonics (400 Hz - 3.2 kHz)
        float env = exp(-pow((n - midpoint) / spread, 2.0f));
        float ext_noise = 0.3f * sin(2.0f * pi * 400.0f * n / fs - pi/3) + 
                          0.2f * sin(2.0f * pi * 800.0f * n / fs - pi/6) +
                          0.2f * sin(2.0f * pi * 1600.0f * n / fs + pi/6) +
                          0.3f * sin(2.0f * pi * 3200.0f * n / fs + pi/3);
        float w_bg = 0.1f * ((float)rand() / RAND_MAX - 0.5f);
        
        x_ext[n] = w_bg + ext_noise * env;
    }

    // Physical Acoustic Path Drift rates
    RowVecF<L_p> dp = (p2 - p1) / static_cast<float>(N);
    RowVecF<L_s> ds = (s2 - s1) / static_cast<float>(N);

    // Metric logging arrays
    vector<float> what_user_hears(N, 0.0f);
    vector<float> noise_at_ear(N, 0.0f);
    vector<float> true_error(N, 0.0f);

    // ========================================================================
    //  4. TIMED LOOP 1: REAL-TIME PRODUCTION ANC PROCESSING
    // ========================================================================
    cout << "Starting Timed Production ANC Loop (" << N << " samples)...\n";

    // Kalman Filter State Matrices (Stack Allocated, Zero Heap Calls)
    SquareMatF<L_w> P     = 5.0f * SquareMatF<L_w>::Identity();
    RowVecF<L_w>    w     = RowVecF<L_w>::Zero();
    RowVecF<L_w>    Q_vec = RowVecF<L_w>::Constant(0.1f);
    RowVecF<L_w>    min_Q = RowVecF<L_w>::Constant(0.001f);

    // Pre-allocated stack temporaries for loop math
    ColVecF<L_w> Px;
    ColVecF<L_w> K;

    float R = 0.1f;
    const float min_R = 0.001f;
    const float alpha = 0.98f;
    const float mu_s  = 0.002f;  // OSPE adaptation rate
    const float gamma = 0.9999f; // Weight leakage factor

    // Parametric Fixed-size Circular Buffers & Linear SIMD Vectors
    RowVecF<L_p> buf_x_air_circ  = RowVecF<L_p>::Zero();
    RowVecF<L_p> buf_x_air_eigen = RowVecF<L_p>::Zero();

    RowVecF<L_w> buf_x_circ      = RowVecF<L_w>::Zero();
    RowVecF<L_w> buf_x_eigen     = RowVecF<L_w>::Zero();

    RowVecF<L_s> buf_c_circ      = RowVecF<L_s>::Zero();
    RowVecF<L_s> buf_c_eigen     = RowVecF<L_s>::Zero();

    RowVecF<L_s> buf_y_spk_circ  = RowVecF<L_s>::Zero();
    RowVecF<L_s> buf_y_spk_eigen = RowVecF<L_s>::Zero();

    RowVecF<L_s> buf_y_anti_circ  = RowVecF<L_s>::Zero();
    RowVecF<L_s> buf_y_anti_eigen = RowVecF<L_s>::Zero();

    RowVecF<L_w> buf_x_p_circ    = RowVecF<L_w>::Zero();
    RowVecF<L_w> buf_x_p_eigen   = RowVecF<L_w>::Zero();

    RowVecF<L_p> p_current = p1;
    RowVecF<L_s> s_current = s1;

    auto start_time = high_resolution_clock::now();

    for (int n = 0; n < N; ++n) {
        // 1. Update physical plant acoustic drift
        p_current += dp;
        s_current += ds;

        // 2. Ingest external reference noise into physical air and DSP buffers
        update_and_unwrap(buf_x_air_circ, buf_x_air_eigen, n, x_ext[n]);
        update_and_unwrap(buf_x_circ, buf_x_eigen, n, x_ext[n]);

        // 3. Ingest user target comms audio into DSP reference
        update_and_unwrap(buf_c_circ, buf_c_eigen, n, comm_msg[n]);

        // 4. Compute Anti-Noise signal via SIMD dot product
        float y_anti = w.dot(buf_x_eigen);
        float y_spk  = y_anti + comm_msg[n];

        // 5. Ingest speaker output into physical acoustic air and DSP history
        update_and_unwrap(buf_y_spk_circ, buf_y_spk_eigen, n, y_spk);
        update_and_unwrap(buf_y_anti_circ, buf_y_anti_eigen, n, y_anti);

        // 6. Compute Physical Microphone interaction (Acoustic superposition)
        float noise_leak       = p_current.dot(buf_x_air_eigen);
        float speaker_acoustic = s_current.dot(buf_y_spk_eigen);
        float int_mic          = noise_leak + speaker_acoustic;

        what_user_hears[n] = int_mic;
        noise_at_ear[n]    = noise_leak;

        // 7. Filtered Reference Generation (x_prime)
        // .head<L_s>() creates a zero-copy fixed slice of the reference vector
        float x_prime = s_est.dot(buf_x_eigen.template head<L_s>());
        update_and_unwrap(buf_x_p_circ, buf_x_p_eigen, n, x_prime);

        // 8. True Error Extraction & Normalized OSPE Adaptation
        float music_acoustic_est = s_est.dot(buf_c_eigen);
        float e_prime            = int_mic - music_acoustic_est;
        
        float c_power = buf_c_eigen.squaredNorm() + 1e-6f;
        s_est += (mu_s / c_power) * e_prime * buf_c_eigen;

        // 9. MFX Error Compensation
        float y_prime        = s_est.dot(buf_y_anti_eigen);
        float y_double_prime = w.dot(buf_x_p_eigen);
        float e_mfx          = e_prime - (y_prime - y_double_prime);

        // 10. Optimized Stack-Allocated Kalman Weight Update
        // .noalias() prevents creation of temporary heap intermediate objects
        Px.noalias() = P * buf_x_p_eigen.transpose();
        float den    = R + buf_x_p_eigen.dot(Px);
        K.noalias()  = Px / den;

        // Apply weight leakage factor and update filter weights
        w = gamma * w - e_mfx * K.transpose();

        // Covariance Matrix Updates
        P.noalias() -= K * Px.transpose();
        P.diagonal() += Q_vec.transpose();

        // Clamp maximum e_mfx error to prevent covariance explosion
        float e_mfx_clamped = std::clamp(e_mfx, -0.5f, 0.5f);

        Q_vec = (alpha * Q_vec + (1.0f - alpha) * (K.transpose() * e_mfx_clamped).cwiseAbs2()).cwiseMax(min_Q);
        R     = std::max(alpha * R + (1.0f - alpha) * e_mfx_clamped * e_mfx_clamped, min_R);

        true_error[n] = e_prime;
    }

    auto stop_time = high_resolution_clock::now();
    auto duration_ms = duration_cast<milliseconds>(stop_time - start_time).count();

    // ========================================================================
    //  5. UNTIMED LOOP 2: ANC-OFF BASELINE SIMULATION
    // ========================================================================
    cout << "Running Untimed ANC-OFF Baseline Loop...\n";
    vector<float> what_user_hears_anc_off(N, 0.0f);
    
    buf_x_air_circ.setZero();  buf_x_air_eigen.setZero();
    buf_c_circ.setZero();      buf_c_eigen.setZero();
    p_current = p1;            s_current = s1;

    for (int n = 0; n < N; ++n) {
        p_current += dp;
        s_current += ds;

        update_and_unwrap(buf_x_air_circ, buf_x_air_eigen, n, x_ext[n]);
        update_and_unwrap(buf_c_circ, buf_c_eigen, n, comm_msg[n]);

        what_user_hears_anc_off[n] = p_current.dot(buf_x_air_eigen) + s_current.dot(buf_c_eigen);
    }

    // ========================================================================
    //  6. PERFORMANCE METRICS & CSV EXPORT
    // ========================================================================
    cout << "\n========================================================\n";
    cout << "--- BENCHMARK & SYSTEM PERFORMANCE RESULTS ---\n";
    cout << "Total Samples Processed: " << N << "\n";
    cout << "Real-World Audio Time:   " << duration_sec << " seconds\n";
    cout << "ANC Loop Processing:     " << duration_ms << " ms\n";
    float cpu_utilization = (duration_ms / 1000.0f / duration_sec) * 100.0f;
    cout << "DSP CPU Utilization:     " << cpu_utilization << " %\n";
    cout << "========================================================\n\n";

    // Resolve the exact directory where KalmanANC.cpp resides
    std::filesystem::path source_dir = std::filesystem::path(__FILE__).parent_path();
    std::filesystem::path csv_path   = source_dir / "anc_performance.csv";

    cout << "Exporting noise power metrics to: " << csv_path << "\n";
    ofstream csv(csv_path);
    csv << "Time_s,dB_Comms,dB_ANC_OFF,dB_ANC_ON\n";

    int win_size = static_cast<int>(0.1f * fs); // 100ms moving window
    float eps = 1e-12f;

    for (int n = win_size; n < N; n += win_size) {
        float p_comms = 0.0f, p_off = 0.0f, p_on = 0.0f;
        for (int k = n - win_size; k < n; ++k) {
            float comms_diff = what_user_hears_anc_off[k] - noise_at_ear[k];
            p_comms += comms_diff * comms_diff;
            p_off   += noise_at_ear[k] * noise_at_ear[k];
            p_on    += true_error[k] * true_error[k];
        }
        p_comms /= win_size;
        p_off   /= win_size;
        p_on    /= win_size;

        float time_sec = n / static_cast<float>(fs);
        csv << time_sec << ","
            << 10.0f * log10(p_comms + eps) << ","
            << 10.0f * log10(p_off + eps) << ","
            << 10.0f * log10(p_on + eps) << "\n";
    }
    csv.close();
    cout << "Export Complete!\n";

    return 0;
}