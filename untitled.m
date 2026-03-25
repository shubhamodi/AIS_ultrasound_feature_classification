clc; clear; close all;

% Input and output paths
input_path = "/run/media/shubham_modi/New Volume/Data/S3/Trial7";
output_path = "/home/shubham_modi/Documents/ais710/data_processed/s1/trial_6";
if ~exist(output_path, 'dir')
    mkdir(output_path);
end

% Patch size
patch_cols = 50;
patch_rows = 10;

% Get list of .mat gesture files
files = dir(fullfile(input_path, '*.mat'));

for k = 1:length(files)
    file_path = fullfile(input_path, files(k).name);
    data = load(file_path);

    % Check if data has expected structure
    if ~isfield(data, 'SMG') || ~isfield(data.SMG, 'BModeData')
        fprintf('Skipping file (missing BModeData): %s\n', files(k).name);
        continue;
    end

    BModeData = data.SMG.BModeData;
    [h, w, c, num_frames] = size(BModeData);  % 4D dimensions

    % Initialize output array
    processed_frames = [];

    for i = 1:num_frames
        % Extract and grayscale the frame
        frame_rgb = squeeze(BModeData(:,:,:,i));
        gray = rgb2gray(frame_rgb);

        % Pad if not divisible
        pad_h = mod(patch_rows - mod(size(gray,1), patch_rows), patch_rows);
        pad_w = mod(patch_cols - mod(size(gray,2), patch_cols), patch_cols);
        gray_padded = padarray(gray, [pad_h, pad_w], 'post');

        % Resize into patches and compute mean of each patch
        [H, W] = size(gray_padded);
        reshaped = reshape(gray_padded, patch_rows, [], W);
        reshaped = permute(reshaped, [1 3 2]);
        reshaped = reshape(reshaped, patch_rows, patch_cols, []);
        patch_means = squeeze(mean(reshaped, [1 2]));

        % Reshape patch averages into 1D vector
        feature_vector = patch_means(:)';

        % Store row-wise
        processed_frames = [processed_frames; feature_vector];
    end

    % Save processed data
    [~, gesture_name, ~] = fileparts(files(k).name);
    save_path = fullfile(output_path, [gesture_name '_processed.mat']);
    save(save_path, 'processed_frames');

    fprintf('Processed %s: Saved %d frames x %d features each to %s\n', ...
            gesture_name, size(processed_frames, 1), size(processed_frames, 2), save_path);
end
