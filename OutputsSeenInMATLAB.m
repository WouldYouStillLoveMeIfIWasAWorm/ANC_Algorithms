clc; clear; close all;

% Load the C++ performance export
filename = 'anc_performance.csv';
if ~exist(filename, 'file')
    error('File %s not found. Run the C++ binary first.', filename);
end

data = readtable(filename);

% Extract time and power channels
t          = data.Time_s;
dB_comms   = data.dB_Comms;
dB_anc_off = data.dB_ANC_OFF;
dB_anc_on  = data.dB_ANC_ON;

% Plot Noise Power Over Time
figure('Name', 'C++ ANC Performance Metrics', 'Color', 'w');
plot(t, dB_comms, 'g', 'LineWidth', 1.5); hold on;
plot(t, dB_anc_off, 'r', 'LineWidth', 1.5);
plot(t, dB_anc_on, 'b', 'LineWidth', 1.5);

grid on;
xlabel('Time (s)', 'FontSize', 11);
ylabel('Noise Power (dB)', 'FontSize', 11);
title('C++ SIMD Kalman ANC Residual Power at Eardrum', 'FontSize', 12);
legend('Target Audio (Comms)', 'Residual at ANC OFF (Passive Only)', ...
       'Residual at ANC ON (C++ FxKalman)', 'Location', 'southwest');