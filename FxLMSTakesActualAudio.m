clc; 
clear variables; 
close all;

%% ========================================================================
%  1. THE PHYSICAL PLANT & ACOUSTIC PATHS
% =========================================================================
% These row vectors represent the physical impulse responses (FIR models)
h1 = [zeros(1, 7), 0.4, 0.2, 0.1, -0.01]; % Primary Path (Pedestrian approaching)
h2 = [zeros(1, 7), 0.4, 0.2, -0.3, 0.1];  % Primary Path (Pedestrian leaving)
s  = [zeros(1, 3), 0.5, -0.1, 0.2];       % Secondary Path (Speaker to Ear) 
g  = [zeros(1, 2), 0.15, 0.05];           % Feedback Path (Speaker to Ext Mic) 

% DSP Factory Estimates 
s_est = s; 
g_est = g;

% Visualize the Acoustic Paths
figure('Name', 'Acoustic Paths');
subplot(2,2,1); freqz(h1, 1); title('h1(z) - Primary Path (Approach)');
subplot(2,2,2); freqz(h2, 1); title('h2(z) - Primary Path (Depart)');
subplot(2,2,3); freqz(s, 1);  title('s(z) - Secondary Path');
subplot(2,2,4); freqz(g, 1);  title('g(z) - Feedback Path');

%% ========================================================================
%  2. SIMULATION SETUP & AUDIO GENERATION
% =========================================================================
% --- Input Signals ---
% 1. User Music: The track you want to protect (DMC5 - Bury the Light)
disp('Loading User Music...');
[my_music_raw, fs] = audioread("Bury the Light - Vergil's battle theme from Devil May Cry 5 Special Edition.mp3");

% Extract 20 seconds of the drop, force mono, and transpose to row vector
tstart = 60;
tend = 120;
istart = tstart * fs;
iend = tend * fs;
my_music = (my_music_raw(istart:iend, 1)' + my_music_raw(istart:iend, 2)') / 2; 
N = length(my_music);
t = (0:N-1) / fs;      

% 2. The Background Noise (Diffuse wind/AC rumble)
w_bg = 0.1 * randn(1, N); 

% 3. The Offending Music (Pedestrian playing BMTH)
disp('Loading External Music...');
[other_music_raw, ~] = audioread("Bring Me The Horizon - Can You Feel My Heart.mp3");
other_music = sqrt(1/2) * (other_music_raw(1:N, 1)' + other_music_raw(1:N, 2)') / 2; 

% Simulate the pedestrian walking by with a Gaussian volume envelope (Bell Curve)
midpoint = max(t) / 2;  % They pass closest to you at exactly halfway
spread = 15;             % Width of the bell curve (controls how fast they walk by)
walking_envelope = exp(-((t - midpoint).^2) / (spread^2));

% Apply the envelope to their music so it fades in and out
other_music = other_music .* walking_envelope;

% What the microphone actually hears (Background wind + Pedestrian music)
w_true = w_bg + other_music;

% --- DSP Algorithm Settings ---
mu_base = 0.1;            % Base learning rate for Normalized LMS
delta   = 1e-3;           % Regularization to prevent division by zero
gamma   = 0.9999;         % Leakage factor (prevents weight drift)
L_c     = 31;             % Adaptive Filter Length
L_s_est = length(s_est);  % Estimated Speaker output filter length
c       = zeros(1, L_c);  % Initialize Adaptive Filter to zero

%% ========================================================================
%  3. REAL-TIME BUFFERS (Memory Allocation)
% =========================================================================
% Physical World Buffers (What the air remembers)
w_bg_buf        = zeros(1, length(h1));  
other_music_buf = zeros(1, length(h1));   
x_phys_buf      = zeros(1, length(s));   

% DSP Internal Buffers (What the chip remembers)
music_buf   = zeros(1, L_s_est);             
x_prime_buf = zeros(1, L_c);                 
w_est_buf   = zeros(1, max(L_c, L_s_est));   

% Output Logging 
x_out                   = zeros(1, N);
error_mic               = zeros(1, N);
noise_at_ear            = zeros(1, N);
what_user_hears         = zeros(1, N);
what_user_hears_anc_off = zeros(1, N); % The A/B Baseline

%% ========================================================================
%  4. THE MAIN DSP LOOP (Sample-by-Sample Processing)
% =========================================================================
disp('Running ANC Time-Domain Simulation...');
for n = 1:N
    
    % --- A. PHYSICAL WORLD (Outside the Headphone) ---
    h_ambient    = h1; 
    h_pedestrian = h_generator(h1, h2, N, n); % Path shifts as person walks past
    
    % Shift the physical air buffers
    w_bg_buf        = [w_bg(n), w_bg_buf(1:end-1)]; 
    other_music_buf = [other_music(n), other_music_buf(1:end-1)]; 
    
    % The Mic hears the combined external noise + speaker leakage
    mic_raw = w_true(n) + dot(g, x_phys_buf(1:length(g))); 
    
    % --- B. DSP CHIP (Anti-Noise Generation) ---
    % 1. Feedback Neutralization
    estimated_leakage = dot(g_est, x_phys_buf(1:length(g_est)));
    w_est = mic_raw - estimated_leakage;
    
    % Update shared reference buffer and music buffer
    w_est_buf = [w_est, w_est_buf(1:end-1)];
    music_buf = [my_music(n), music_buf(1:end-1)]; 
    
    % 2. Adaptive Filter: Generate raw anti-noise
    anti_noise = dot(c, w_est_buf(1:L_c)); 
    
    % 3. Final Output: Mix anti-noise with user's music
    x_out(n) = anti_noise + my_music(n); 
    x_phys_buf = [x_out(n), x_phys_buf(1:end-1)];
    
    % 4. Filtered-X setup for FxLMS
    x_prime = dot(s_est, w_est_buf(1:L_s_est));
    x_prime_buf = [x_prime, x_prime_buf(1:end-1)];
    
    % --- C. PHYSICAL WORLD (Inside the Ear) ---
    % Eardrum receives ambient wind and pedestrian music through different paths
    noise_at_ear(n) = dot(h_ambient, w_bg_buf) + dot(h_pedestrian, other_music_buf);
    
    % Reality 1: ANC is ON (Speaker plays anti-noise + DMC5)
    speaker_at_ear = dot(s, x_phys_buf); 
    what_user_hears(n) = noise_at_ear(n) + speaker_at_ear; 
    
    % Reality 2: ANC is OFF (Speaker ONLY plays DMC5)
    what_user_hears_anc_off(n) = noise_at_ear(n) + dot(s, music_buf);
    
    % --- D. DSP CHIP (FxLMS Adaptation) ---
    % 5. Music Compensation: Algorithm ignores user's music
    music_at_ear_est = dot(s_est, music_buf);
    error_mic(n)     = what_user_hears(n) - music_at_ear_est; 
    
    % 6. FxNLMS Update (Normalized & Leaky)
    mu = mu_base / (delta + dot(x_prime_buf, x_prime_buf));
    c = gamma * c - mu * error_mic(n) * x_prime_buf;
    
end

%% ========================================================================
%  5. TIME DOMAIN PLOTS
% =========================================================================
figure('Name', 'Time Domain Analysis');
subplot(3,1,1);
plot(t, w_true, 'r');
title('1. External Sound (Background + BMTH Swell)');
ylabel('Amplitude');

subplot(3,1,2);
plot(t, my_music, 'g');
title('2. Your Music (DMC5)');
ylabel('Amplitude');

subplot(3,1,3);
plot(t, what_user_hears, 'b');
title('3. Eardrum Reality (ANC ON)');
xlabel('Time (s)'); ylabel('Amplitude');

%% ========================================================================
%  6. NORMALIZATION AND AUDIO EXPORT
% ========================================================================
disp('Normalizing and exporting audio files...');

% Normalize both signals to perfectly span [-1, 1] to prevent clipping
norm_factor_off = max(abs(what_user_hears_anc_off));
norm_factor_on  = max(abs(what_user_hears));

audio_out_off = what_user_hears_anc_off / norm_factor_off;
audio_out_on  = what_user_hears / norm_factor_on;

% Write to .wav files
audiowrite('1_Eardrum_ANC_OFF.wav', audio_out_off, fs);
audiowrite('2_Eardrum_ANC_ON.wav', audio_out_on, fs);

disp('Export Complete! Check your MATLAB folder for the .wav files.');

%% ========================================================================
%  7. PERFORMANCE METRICS (Residual Power Over Time)
% =========================================================================
disp('Calculating Performance Metrics...');

% We want a smooth power envelope, so we use a moving average over a small window
% 0.1 seconds (100ms) is standard for tracking perceived audio power
window = round(0.1 * fs); 

% Music power
power_actual_music = movmean((what_user_hears_anc_off - noise_at_ear).^2, window);

% ANC OFF Residual Power (MSE)
% As you deduced, this is exactly the raw noise_at_ear squared!
power_anc_off = movmean(noise_at_ear.^2, window);

% ANC ON Residual Power (MSE)
% As you deduced, this is exactly our error_mic squared!
power_anc_on = movmean(error_mic.^2, window);

% Convert to Decibels for plotting (Use 10*log10 for power/squared signals)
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
legend('Actual Music', 'Residual at ANC OFF (Passive Only)', 'Residual at ANC ON (FxNLMS)');
grid on;

% Calculate a single number for total cancellation
mean_cancellation_dB = mean(dB_anc_off - dB_anc_on);
disp(['Average Noise Reduction: ', num2str(mean_cancellation_dB), ' dB']);

%% ========================================================================
%  HELPER FUNCTIONS
% =========================================================================
function h = h_generator(h1, h2, N, n)
    % Smooth linear sweep from h1 to h2 over the entire simulation
    progress = n / N;
    h = (1 - progress) * h1 + progress * h2;
end