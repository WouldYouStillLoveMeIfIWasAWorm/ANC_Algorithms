clc; 
clear variables; 
close all;

%% ========================================================================
%  1. THE PHYSICAL PLANT & ACOUSTIC PATHS (EXTENDED FIR)
% =========================================================================
% Primary Path P(z): Extended to 80 taps. 
% Features a longer delay (sound traveling through air + headphone shell) and a reverberant tail.
delay_p1 = 10;
L_p = 71;
p1 = zeros(1, L_p);
p1(delay_p1:end) = 0.5 * exp(-0.1 * (0:(L_p-delay_p1))) .* sin(0.3 * pi * (0:(L_p-delay_p1)));
p1 = filter([0.2 0.5 0.2], 1, p1); % Smooth high frequencies to avoid nulls

delay_p2 = 18; % Source moved to a different angle/distance
p2 = zeros(1, L_p);
p2(delay_p2:end) = 0.4 * exp(-0.08 * (0:(L_p-delay_p2))) .* sin(0.25 * pi * (0:(L_p-delay_p2)));
p2 = filter([0.2 0.5 0.2], 1, p2);

% Secondary Path S(z): Extended to L_s taps.
% Features a shorter delay (speaker is very close to the mic) and a strong initial peak.
delay_s = 3;
L_s = 35;
s1 = zeros(1, L_s);
s1(delay_s:end) = 0.8 * exp(-0.15 * (0:(L_s-delay_s))); % Strong direct path
s1(delay_s+10:end) = s1(delay_s+10:end) - 0.2 * exp(-0.2 * (0:(L_s-delay_s-10))); % Cup reflection
s1 = filter([0.5 0.5], 1, s1); % Smooth to prevent deep frequency nulls

% S2 simulates the headset shifting, compressing the ear pad, altering the reflections
s2 = s1; 

% Factory Estimate
s_est = s1;

%% ========================================================================
%  2. SIMULATION SETUP & AUDIO GENERATION
% =========================================================================
% --- Input Signals ---
% 1. The Comms / User Audio (What we want to protect)
disp('Loading User Audio...');
[music_raw, fs] = audioread("Bury the Light - Vergil's battle theme from Devil May Cry 5 Special Edition.mp3");

tstart = 60; tend = 80;
istart = tstart * fs; iend = tend * fs;
c_music = (music_raw(istart:iend, 1)' + music_raw(istart:iend, 2)') / 2; % Force Mono, row vector
N = length(c_music);
t = (0:N-1) / fs;      

% 2. The Background Noise (Diffuse wind/AC rumble)
w_bg = 0.1 * randn(1, N); 

% 3. The External Dynamic Noise (Pedestrian playing BMTH)
disp('Loading External Noise...');
[ext_music_raw, ~] = audioread("Bring Me The Horizon - Can You Feel My Heart.mp3");
ext_music = sqrt(1/2) * (ext_music_raw(1:N, 1)' + ext_music_raw(1:N, 2)') / 2; 

% Simulate the pedestrian walking by with a Gaussian volume envelope
midpoint = max(t) / 2;  
spread = 5;             
walking_envelope = exp(-((t - midpoint).^2) / (spread^2));
ext_music = ext_music .* walking_envelope;

% Total external noise hitting the outside of the headset
x_ext = w_bg + ext_music;

% --- DSP Algorithm Settings ---
mu_base = 0.1;            % Base learning rate for Normalized LMS
delta   = 1e-3;           % Regularization to prevent division by zero
gamma   = 0.9999;         % Leakage factor (prevents weight drift)
L_w     = 103;             % Adaptive Filter Length (Number of FIR taps)
L_s_est = length(s_est);  % Length of the Secondary Path estimate
w       = zeros(N, L_w);  % Initialize Adaptive Filter weights to zero
P       = 5*eye(L_w);
Q_vec = 0.1 * ones(1, L_w); 
min_Q = 0.001 * ones(1, L_w);
R       = 0.1;
min_R   = 0.001;
alpha = 0.98;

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

tic

%% ========================================================================
%  4. THE MAIN DSP LOOP (Sample-by-Sample Processing)
% =========================================================================
disp('Running Dual-Mic ANC Time-Domain Simulation...');
for n = 1:N

    % Vary the S(z) to be different from factory
    s = ((N-n)*s1 + n*s2)/N;
    
    % --- A. PHYSICAL WORLD (Outside the Headset) ---
    % 1. Dynamic acoustic path as the pedestrian walks past
    p_current = p_generator(p1, p2, N, n); 
    
    % Shift the physical external air buffer
    buf_x_air = [x_ext(n), buf_x_air(1:end-1)]; 
    
    % The external microphone simply captures the raw environment
    % (Feedback loop from the speaker is physically negligible in closed-back designs)
    x_ext_mic = x_ext(n); 
    
    % --- B. DSP CHIP (Anti-Noise Generation) ---
    % 2. Shift DSP input buffers
    buf_x = [x_ext_mic, buf_x(1:end-1)];
    buf_c = [c_music(n), buf_c(1:end-1)]; 
    
    % 3. Adaptive Filter: Generate raw anti-noise (Dot Product)
    y_anti = dot(w(n, :), buf_x); 
    buf_y_anti = [y_anti, buf_y_anti(1:end-1)];
    
    % 4. Hardware DAC Mix: Add user's comms/music to the anti-noise
    y_spk = y_anti + c_music(n); 
    
    % --- C. PHYSICAL WORLD (Inside the Earcup) ---
    % Shift the physical speaker air buffer
    buf_y_spk = [y_spk, buf_y_spk(1:end-1)];
    
    % 5. Acoustic Superposition at the Error Mic
    % The internal mic physically measures the leaked noise PLUS the speaker output
    noise_leak       = dot(p_current, buf_x_air);
    speaker_acoustic = dot(s, buf_y_spk); 
    e_mic            = noise_leak + speaker_acoustic; 
    
    % Assuming the eardrum is in the Zone of Quiet, this is what the user hears
    what_user_hears(n) = e_mic; 
    
    % Baseline calculation: What if the speaker only played the music?
    what_user_hears_anc_off(n) = noise_leak + dot(s, buf_c);
    
    % --- D. DSP CHIP (FxLMS Adaptation) ---
    % 6. Filtered-X Reference Generation
    % Filter the external mic input through the secondary path estimate
    x_prime = dot(s_est, buf_x(1:L_s_est));
    buf_x_p = [x_prime, buf_x_p(1:end-1)];
    
    % 7. True Error Extraction & MFX Compensation
    % Subtract known comms audio
    music_acoustic_est = dot(s_est, buf_c);
    e_prime            = e_mic - music_acoustic_est; 
    
    % MFX Step A: Acoustic Reality (Anti-noise filtered by secondary path)
    % This represents what physically happened in the earcup.
    y_prime = dot(s_est, buf_y_anti);
    
    % MFX Step B: Commutative Expectation (Filtered reference * current weights)
    % This represents what the algorithm *assumes* happened.
    y_double_prime = dot(w(n, :), buf_x_p);
    
    % MFX Step C: The Commutativity Gap
    v_comp = y_prime - y_double_prime;
    
    % MFX Step D: The Compensated Error
    e_mfx = e_prime - v_comp;
    
    % 8. FxNLMS Weight Update (Normalized & Leaky)
    % Calculate Kalman Gain (K will be an L_w x 1 column vector)
    K = (P * buf_x_p') / (R + buf_x_p * P * buf_x_p');
    
    if (n < N)
        % Update weights (transpose K to match your 1 x L_w weight row vector)
        w(n+1, :) = w(n, :) - e_mfx * K';
    
        % Update Covariance Matrix for the next sample
        % Evaluates (1x121) * (121x121) -> (1x121) vector, THEN multiplies by K
        P = P - K * (buf_x_p * P);
        P(1:L_w+1:end) = P(1:L_w+1:end) + Q_vec;

        % Update errors
        Q_vec = max(alpha * Q_vec + (1-alpha) * (K' * e_mfx).^2, min_Q);
        R = max(alpha*R + (1-alpha)*e_mfx^2, min_R);

    end
    
    % Save metrics for plotting
    true_error(n)   = e_prime;
    noise_at_ear(n) = noise_leak;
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

%% ========================================================================
%  6. NORMALIZATION AND AUDIO EXPORT
% ========================================================================
disp('Normalizing and exporting audio files...');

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

%% ========================================================================
%  HELPER FUNCTIONS
% =========================================================================
function p = p_generator(p1, p2, N, n)
    % Smooth linear sweep from p1 to p2 over the entire simulation
    % Simulates the changing spatial acoustic path of a moving source
    progress = n / N;
    p = (1 - progress) * p1 + progress * p2;
end