clc; 
clear variables; 
close all;

%% ========================================================================
%  1. THE PHYSICAL PLANT & ACOUSTIC PATHS (IIR/FIR MODELS)
% =========================================================================

% Primary Path P(z): Transfer function of external noise through the headset

delay_p1 = 10; 
L_p = 32;
p1 = zeros(1, L_p);
p1(delay_p1+1:end) = 0.2 * exp(-0.2 * (1:(L_p-delay_p1))) .* sin(0.1 * pi * (1:(L_p-delay_p1)));
p1 = filter([0.4 0.9 0.4], 1, p1); % Low-pass smoothing

delay_p2 = 13; % Source moved spatial location
p2 = zeros(1, L_p);
p2(delay_p2+1:end) = 0.2 * exp(-0.1 * (1:(L_p-delay_p2))) .* sin(0.2 * pi * (1:(L_p-delay_p2)));
p2 = filter([0.4 0.9 0.4], 1, p2);

% Secondary Path S(z): Transfer function from speaker to error mic
delay_s = 3;
L_s = 16;
s1 = zeros(1, L_s);
s1(delay_s+1:end) = 0.15 * exp(-0.2 * (1:(L_s-delay_s))); 
s1(delay_s+8:end) = s1(delay_s+8:end) - 0.05 * exp(-0.2 * (1:(L_s-delay_s-7))); 

% Simulated physical drift (e.g., headset shifting over time)
s2 = s1 .* (1 + 0.3 * sin(pi * (1:L_s)/L_s));

% Smooth both filters
s1 = filter([0.7 0.7], 1, s1); 
s2 = filter([0.7 0.7], 1, s2);

% DSP Factory Estimate is very incorrect
s_fac = (4*s1 + 3*s2)/7;
s_est = s_fac;

figure; 
freqz(s1);
title('s1');
figure; 
freqz(s2);
title('s2');
figure; 
freqz(s_est);
title('factory estimate');
figure;
freqz(p1);
title('p1');
figure;
freqz(p2);
title('p2');

%% ========================================================================
%  2. SIMULATION SETUP & AUDIO GENERATION
% =========================================================================

% --- Input Signals ---
% 1. The Comms / User Audio (What we want to protect)
disp('Loading User Audio...');
[music_raw, fs] = audioread("Bury the Light - Vergil's battle theme from Devil May Cry 5 Special Edition.mp3");

tstart = 10; tend = 70;
istart = tstart * fs + 1; 
iend = tend * fs;
c_music = (music_raw(istart:iend, 1)' + music_raw(istart:iend, 2)') / 2; % Force Mono, row vector
N = length(c_music);
t = (istart:iend) / fs;      

% 2. The Background Noise (Diffuse wind/AC rumble)
w_bg = 0.1 * randn(1, N); 

% 3. The External Dynamic Noise (Pedestrian playing BMTH)
disp('Loading External Noise...');
[ext_music_raw, ~] = audioread("Bring Me The Horizon - Can You Feel My Heart.mp3");
ext_music = sqrt(1/2) * (ext_music_raw(1:N, 1)' + ext_music_raw(1:N, 2)') / 2; 

% Simulate the pedestrian walking by with a Gaussian volume envelope
midpoint = (tend-tstart)/2;  
spread = midpoint/2;             
walking_envelope = exp(-((t - midpoint).^2) / (spread^2));
ext_music = ext_music .* walking_envelope;

% Total external noise hitting the outside of the headset
x_ext = w_bg + ext_music;

% --- DSP Algorithm Settings ---
L_w     = 64;               % Adaptive Filter Length (Number of FIR taps)
L_s_est = length(s_est);    % Length of the Secondary Path estimate
w       = zeros(N, L_w);    % Initialize Adaptive Filter weights to zero
P       = 5*eye(L_w);
Q_vec = 0.1 * ones(1, L_w); % What I think the covariance of q in w(n+1) = Aw(n) + q(n)
min_Q = 0.001 * ones(1, L_w);
R       = 0.1;              % Measurement error 
min_R   = 0.001; 
alpha = 0.98;               % Error change rate
mu_s = 0.01;                % Adaptation rate for OSPE
gamma = 0.9999;             % Weights decay constant

%% ========================================================================
%  3. REAL-TIME TAPPED-DELAY LINE BUFFERS
% =========================================================================

% Physical World Buffers (Acoustic propagation states)
buf_x_air = zeros(1, length(p1)); % Physical air carrying external noise
buf_y_spk = zeros(1, length(s1));  % Physical air carrying speaker output

% DSP Internal Buffers (Memory registers on the SoC)
buf_x      = zeros(1, L_w);        % State vector for external mic input
buf_x_p    = zeros(1, L_w);        % State vector for filtered reference
buf_c      = zeros(1, L_s_est);    % State vector for known comms/music
buf_y_anti = zeros(1, L_s_est);

% Output Logging 
true_error              = zeros(1, N);
noise_at_ear            = zeros(1, N);
what_user_hears         = zeros(1, N);
what_user_hears_anc_off = zeros(1, N); 
s_err_ospe = zeros(1, N);
s_err_ac = zeros(1,N);

tic

%% ========================================================================
%  4. THE MAIN DSP LOOP (Sample-by-Sample Processing)
% =========================================================================

disp('Running Optimized Dual-Mic ANC Simulation...');

% Pre-calculate linear step sizes to eliminate function call overhead
dp = (p2 - p1) / N;
ds = (s2 - s1) / N;

p_current = p1;
s = s1;

for n = 1:N
    % 1. Incremental path updates (replaces p_generator)
    p_current = p_current + dp;
    s = s + ds; 
    s_err_ac(n) = rms(s - s_fac);
    
    % --- A. PHYSICAL WORLD ---
    buf_x_air = [x_ext(n), buf_x_air(1:end-1)]; 
    x_ext_mic = x_ext(n); 
    
    % --- B. DSP CHIP ---
    buf_x = [x_ext_mic, buf_x(1:end-1)];
    buf_c = [c_music(n), buf_c(1:end-1)]; 
    
    % Generate anti-noise using highly optimized inner product (A * B')
    y_anti = w(n, :) * buf_x'; 
    buf_y_anti = [y_anti, buf_y_anti(1:end-1)];
    
    y_spk = y_anti + c_music(n); 
    
    % --- C. PHYSICAL WORLD ---
    buf_y_spk = [y_spk, buf_y_spk(1:end-1)];
    
    noise_leak       = p_current * buf_x_air';
    speaker_acoustic = s * buf_y_spk'; 
    int_mic            = noise_leak + speaker_acoustic; 
    
    what_user_hears(n) = int_mic; 
    what_user_hears_anc_off(n) = noise_leak + (s * buf_c');
        
    % --- D. DSP CHIP (MFX Adaptation) ---

    x_prime = s_est * buf_x(1:L_s_est)';
    buf_x_p = [x_prime, buf_x_p(1:end-1)];
    
    % 7. True Error Extraction (Music Subtraction)
    music_acoustic_est = s_est * buf_c';
    e_prime            = int_mic - music_acoustic_est; 
    
    % --- OSPE (Online Secondary Path Estimation) ---
    % Update using ONLY the uncorrelated comms reference and the true error
    s_est = s_est + mu_s * e_prime * buf_c;
    
    % MFX Compensation
    y_prime        = s_est * buf_y_anti'; % only first sample is current w, rest are past w
    y_double_prime = w(n, :) * buf_x_p';  % Current w times estimated s-passed x
    v_comp         = y_prime - y_double_prime;
    e_mfx          = e_prime - v_comp;
    
    % 8. Optimized Kalman Weight Update
    if (n < N)
        % Cache the P * x matrix-vector product to halve O(N^2) operations
        Px = P * buf_x_p'; 
        
        % Denominator is a scalar
        den = R + (buf_x_p * Px); 
        K = Px / den; 
        
        w(n+1, :) = gamma*w(n, :) - e_mfx * K';
        
        % Outer product update using cached Px
        P = P - (K * Px'); 
        P(1:L_w+1:end) = P(1:L_w+1:end) + Q_vec;

        % Update tracking errors
        Q_vec = max(alpha * Q_vec + (1-alpha) * (K' * e_mfx).^2, min_Q);
        R = max(alpha * R + (1-alpha) * e_mfx^2, min_R);
    end
    
    true_error(n)   = e_prime;
    noise_at_ear(n) = noise_leak;
    s_err_ospe(n) = rms(s - s_est);

end

toc

%% ========================================================================
%  5. TIME DOMAIN PLOTS
% =========================================================================

figure('Name', 'Time Domain Analysis');
subplot(3,1,1);
plot(t, x_ext, 'r');
title('1. External Sound (Background + BMTH Swell)');
ylabel('Amplitude');

subplot(3,1,2);
plot(t, c_music, 'g');
title('2. Your Comms / Music (DMC5)');
ylabel('Amplitude');

subplot(3,1,3);
plot(t, what_user_hears, 'b');
title('3. Eardrum Reality (ANC ON)');
xlabel('Time (s)'); ylabel('Amplitude');

figure('Name', 'Secondary Path Energy Error');
hold on;
plot(t, s_err_ospe);
plot(t, s_err_ac);
title('OSPE versus Factory');
legend('OSPE', 'Factory');


%% ========================================================================
%  6. NORMALIZATION AND AUDIO EXPORT
% =========================================================================


norm_factor_off = max(abs(what_user_hears_anc_off));
norm_factor_on  = max(abs(what_user_hears));

audio_out_off = what_user_hears_anc_off / norm_factor_off;
audio_out_on  = what_user_hears / norm_factor_on;

audiowrite('1_Eardrum_ANC_OFF.wav', audio_out_off, fs);
audiowrite('2_Eardrum_ANC_ON.wav', audio_out_on, fs);

disp('Export Complete! Check your MATLAB folder for the .wav files.');

%% ========================================================================
%  7. PERFORMANCE METRICS (Residual Power Over Time)
% =========================================================================

disp('Calculating Performance Metrics...');

window = round(0.1 * fs); 

% Actual music power baseline
power_actual_music = movmean((what_user_hears_anc_off - noise_at_ear).^2, window);

% ANC OFF Residual Power (Raw acoustic leak)
power_anc_off = movmean(noise_at_ear.^2, window);

% ANC ON Residual Power (The true error the algorithm was fighting)
power_anc_on = movmean(true_error.^2, window);

dB_actual_music = 10 * log10(power_actual_music + eps);
dB_anc_off      = 10 * log10(power_anc_off + eps);
dB_anc_on       = 10 * log10(power_anc_on + eps);

figure('Name', 'ANC Performance Metrics'); 
plot(t, dB_actual_music, 'g', 'LineWidth', 1.5)
hold on;
plot(t, dB_anc_off, 'r', 'LineWidth', 1.5); 
plot(t, dB_anc_on, 'b', 'LineWidth', 1.5);
title('Residual Noise Power at Eardrum (Moving Average MSE)');
xlabel('Time (s)');
ylabel('Noise Power (dB)');
legend('Target Audio (Comms)', 'Residual at ANC OFF (Passive Only)', 'Residual at ANC ON (FxNLMS)');
grid on;

% Filter weight evolution
figure('Name', 'Adaptive Filter Weights');
hold on;
for i = 1:L_w
    plot(t, w(:, i));
end
title('FIR Filter Coefficients Over Time');
xlabel('Time (s)'); ylabel('Weight Magnitude');