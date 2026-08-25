clc; 
clear variables; 
close all;

%% ========================================================================
%  1. THE PHYSICAL PLANT & ACOUSTIC PATHS
% =========================================================================

% These row vectors represent the physical impulse responses (FIR models)
h1 = [zeros(1, 7), 0.4, 0.2, 0.1, -0.01]; % Primary Path (Start: Ext to Ear)
h2 = [zeros(1, 7), 0.4, 0.2, -0.3, 0.1];  % Primary Path (End: Ext to Ear)
s  = [zeros(1, 3), 0.5, -0.1, 0.2];       % Secondary Path (Speaker to Ear)
g  = [zeros(1, 2), 0.15, 0.05];           % Feedback Path (Speaker to Ext Mic)

% DSP Factory Estimates (Assume perfect calibration for this simulation)
s_est = s; 
g_est = g;

% Visualize the Acoustic Paths
figure;
freqz(h1, 1); 
title('h1(z) - Primary Path (Start)');
figure;
freqz(h2, 1); 
title('h2(z) - Primary Path (End)');
figure;
freqz(s, 1);  
title('s(z) - Secondary Path');
figure;
freqz(g, 1);  
title('g(z) - Feedback Path');

%% ========================================================================
%  2. SIMULATION SETUP & AUDIO GENERATION
% =========================================================================

fs = 44.1e3;            % Sample rate (44.1 kHz)
N  = 2 * fs;            % Simulate 2 seconds of audio
t  = (0:N-1) / fs;      % Time vector

% --- Input Signals ---
% 1. The Background Noise (Diffuse, constant)
w_bg = 0.5 * randn(1, N); 

% 2. The Realistic Honk (Moving point source)
car_position = linspace(-5, 5, N); % Simulates car moving from -2 to +2

% Amplitude swells as it passes 0 (closest point)
honk_amp = 2.0 * exp(-(car_position.^2) / 1.0); 

% Doppler Shift: Starts ~850 Hz, drops to ~750 Hz
honk_freq = 800 - 50 * atan(5 * car_position); 

% To make a sine wave with changing frequency, we integrate the frequency to get phase
honk_phase = cumsum(honk_freq) / fs * 2 * pi; 
honk = honk_amp .* sin(honk_phase);

% What the microphone actually hears (The superposition)
w_true = w_bg + honk;

% 3. User Music: A continuous 300 Hz bassline to protect from cancellation
music_in = 1.0 * sin(2 * pi * 300 * t);

% --- DSP Algorithm Settings ---
% DSP Settings
mu_base = 0.1;       % Base learning rate for Normalized LMS
delta = 1e-4;        % Regularization to prevent division by zero
gamma = 0.9999;      % Leakage factor (pulls weights to zero over time)
L_c = 31;            % Give it these many taps
L_s_est = length(s_est);  % Estimated Speaker output filter length
c = zeros(1, L_c);        % Initialize Adaptive Filter to zero

%% ========================================================================
%  3. REAL-TIME BUFFERS (Memory Allocation)
% =========================================================================

% Physical World Buffers (What the air remembers)
% the actual mic is only fed their sum after proper filter modelling, this is the physics engine
w_bg_buf   = zeros(1, length(h1));  % background noise buffer
honk_buf   = zeros(1, length(h1));  % honk buffer 
x_phys_buf = zeros(1, length(s));   % Speaker output travelling to ear & mic

% DSP Internal Buffers (What the chip remembers)
music_buf   = zeros(1, L_s_est);             % Music history for compensation
x_prime_buf = zeros(1, L_c);                 % Filtered-X history for FxLMS
w_est_buf   = zeros(1, max(L_c, L_s_est));   % Shared buffer for clean reference

% Output Logging (For plotting)
x_out                   = zeros(1, N);
error_mic               = zeros(1, N);
what_user_hears         = zeros(1, N);
what_user_hears_anc_off = zeros(1, N); % NEW: The A/B Baseline
mu_max = 0;
mu_min = 0;

%% ========================================================================
%  4. THE MAIN DSP LOOP (Sample-by-Sample Processing)
% =========================================================================

for n = 1:N
    
    % --- A. PHYSICAL WORLD (Outside the Headphone) ---
    h_ambient = h1; % Ambient noise path never changes
    h_horn = h_generator(h1, h2, N, n); % Horn path sweeps as car moves
    
    % Shift the physical air buffers
    w_bg_buf = [w_bg(n), w_bg_buf(1:end-1)]; 
    honk_buf = [honk(n), honk_buf(1:end-1)]; 
    
    % The Mic hears the combined noise + speaker leakage
    mic_raw = w_true(n) + dot(g, x_phys_buf(1:length(g))); 
    
    % --- B. DSP CHIP (Anti-Noise Generation) ---
    % 1. Feedback Neutralization: Subtract estimated leakage (anti-noise & music)
    estimated_leakage = dot(g_est, x_phys_buf(1:length(g_est)));
    w_est = mic_raw - estimated_leakage;
    
    % Update shared reference buffer and music buffer
    w_est_buf = [w_est, w_est_buf(1:end-1)];
    music_buf = [music_in(n), music_buf(1:end-1)]; 
    
    % 2. Adaptive Filter: Generate raw anti-noise using the first L_c samples
    anti_noise = dot(c, w_est_buf(1:L_c)); 
    
    % 3. Final Output: Mix anti-noise with user's music and send to DAC
    x_out(n) = anti_noise + music_in(n); 
    x_phys_buf = [x_out(n), x_phys_buf(1:end-1)];
    
    % 4. Filtered-X: Push clean ref through s_est clone for the FxLMS update
    x_prime = dot(s_est, w_est_buf(1:L_s_est));
    x_prime_buf = [x_prime, x_prime_buf(1:end-1)];
    
    % --- C. PHYSICAL WORLD (Inside the Ear) ---
    % The eardrum receives the ambient noise and honk through DIFFERENT paths!
    noise_at_ear = dot(h_ambient, w_bg_buf) + dot(h_horn, honk_buf);
    
    % Reality 1: ANC is ON (Speaker plays anti-noise + music)
    speaker_at_ear = dot(s, x_phys_buf); 
    what_user_hears(n) = noise_at_ear + speaker_at_ear; 
    
    % Reality 2: ANC is OFF (Speaker ONLY plays music)
    % music_buf contains the raw music history, s is the physical speaker
    what_user_hears_anc_off(n) = noise_at_ear + dot(s, music_buf);
    
    % --- D. DSP CHIP (FxLMS Adaptation) ---
    % 5. Music Compensation: Algorithm must ignore the user's music
    music_at_ear_est = dot(s_est, music_buf);
    error_mic(n)     = what_user_hears(n) - music_at_ear_est; 
    
    % 6. FxLMS Update: Adjust filter weights using the isolated noise error
    mu = mu_base/(delta + dot(x_prime_buf, x_prime_buf));
    if (mu > mu_max)
        mu_max = mu;
    elseif (mu < mu_min)
        mu_min = mu;
    end
    c = gamma*c - mu * error_mic(n) * x_prime_buf;
    
end

%% ========================================================================
%  5. TIME DOMAIN PLOTS
% =========================================================================

figure('Name', 'Time Domain Analysis');
subplot(3,1,1);
plot(t, w_true, 'r');
title('1. True Outside Noise (Background + 800Hz Honk)');
ylabel('Amplitude');

subplot(3,1,2);
plot(t, music_in, 'g');
title('2. Original 300Hz Music Track');
ylabel('Amplitude');

subplot(3,1,3);
plot(t, what_user_hears, 'b');
title('3. What the Eardrum Actually Hears (Music Preserved, Noise Cancelled)');
xlabel('Time (s)'); ylabel('Amplitude');

%% ========================================================================
%  6. FREQUENCY DOMAIN (SPECTROGRAMS)
% ========================================================================
% Calculate STFTs
[SWUH, f_stft, t_stft] = stft(what_user_hears, fs, 'Window', hamming(512), ...
                              'OverlapLength', 256, 'FFTLength', 512, 'FrequencyRange', 'onesided');
                              
% NEW: Calculate STFT for the ANC OFF baseline
[S_OFF, ~, ~]          = stft(what_user_hears_anc_off, fs, 'Window', hamming(512), ...
                              'OverlapLength', 256, 'FFTLength', 512, 'FrequencyRange', 'onesided');

% Convert to Decibels
SWUH_dB  = 20 * log10(abs(SWUH) + eps);
S_OFF_dB = 20 * log10(abs(S_OFF) + eps);

% Plot: ANC OFF (Baseline)
figure('Name', 'Spectrogram: ANC OFF');
imagesc(t_stft, f_stft, S_OFF_dB);
axis xy; colormap('turbo'); colorbar;
title('What the Eardrum Hears (ANC OFF - Music + Noise)');
xlabel('Time (s)'); ylabel('Frequency (Hz)');
ylim([0 2000]);

% Plot: ANC ON
figure('Name', 'Spectrogram: ANC ON');
imagesc(t_stft, f_stft, SWUH_dB);
axis xy; colormap('turbo'); colorbar;
title('What the Eardrum Hears (ANC ON - Noise Cancelled)');
xlabel('Time (s)'); ylabel('Frequency (Hz)');
ylim([0 2000]);

%% ========================================================================
%  HELPER FUNCTIONS
% =========================================================================

function h = h_generator(h1, h2, N, n)
    % Smooth linear sweep from h1 to h2 over the entire simulation
    progress = n / N;
    h = (1 - progress) * h1 + progress * h2;
end