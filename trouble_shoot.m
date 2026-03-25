clc; clear;

% Directories
train_dirs = {
    '/home/shubham_modi/Documents/ais710/data_processed/s1/trial_1', ...
    '/home/shubham_modi/Documents/ais710/data_processed/s1/trial_2', ...
    '/home/shubham_modi/Documents/ais710/data_processed/s1/trial_3', ...
    '/home/shubham_modi/Documents/ais710/data_processed/s1/trial_4', ...
    '/home/shubham_modi/Documents/ais710/data_processed/s1/trial_5'
};
test_dir = '/home/shubham_modi/Documents/ais710/data_processed/s1/trial_6';

% Initialize
train_features = [];
train_labels = [];
test_features = [];
test_labels = [];

% Load training data
for i = 1:length(train_dirs)
    files = dir(fullfile(train_dirs{i}, '*_processed.mat'));
    for j = 1:length(files)
        file_path = fullfile(train_dirs{i}, files(j).name);
        data = load(file_path);
        if isfield(data, 'processed_frames')
            gesture_name = erase(files(j).name, '_processed.mat');
            frames = data.processed_frames;
            n = min(125, size(frames, 1));
            train_features = [train_features; frames(1:n, :)];
            train_labels = [train_labels; repmat({gesture_name}, n, 1)];
        end
    end
end

% Load testing data
files = dir(fullfile(test_dir, '*_processed.mat'));
for j = 1:length(files)
    file_path = fullfile(test_dir, files(j).name);
    data = load(file_path);
    if isfield(data, 'processed_frames')
        gesture_name = erase(files(j).name, '_processed.mat');
        frames = data.processed_frames;
        n = min(125, size(frames, 1));
        test_features = [test_features; frames(1:n, :)];
        test_labels = [test_labels; repmat({gesture_name}, n, 1)];
    end
end

%% Check dimensions
fprintf('\n=== Dataset Summary ===\n');
fprintf('Training samples: %d\n', size(train_features, 1));
fprintf('Testing samples: %d\n', size(test_features, 1));
fprintf('Feature dimension: %d\n', size(train_features, 2));

%% Check sample labels
disp('Sample training labels:');
disp(train_labels(1:5));
disp('Sample testing labels:');
disp(test_labels(1:5));

%% Check unique labels
fprintf('\nUnique gesture labels in training:\n');
disp(unique(train_labels));
fprintf('\nUnique gesture labels in testing:\n');
disp(unique(test_labels));

%% Check for all-zero rows
zero_train_rows = sum(all(train_features == 0, 2));
zero_test_rows = sum(all(test_features == 0, 2));
fprintf('\nZero-vector rows in training data: %d\n', zero_train_rows);
fprintf('Zero-vector rows in testing data: %d\n', zero_test_rows);
