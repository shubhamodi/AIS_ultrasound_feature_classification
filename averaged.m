clc; clear; close all;

% Paths
train_paths = {
    '/home/shubham_modi/Documents/ais710/data_processed/s1/trial_3', 
    '/home/shubham_modi/Documents/ais710/data_processed/s1/trial_1',
    '/home/shubham_modi/Documents/ais710/data_processed/s1/trial_5',
    '/home/shubham_modi/Documents/ais710/data_processed/s1/trial_4',
    '/home/shubham_modi/Documents/ais710/data_processed/s1/trial_5',
};
test_path = '/home/shubham_modi/Documents/ais710/data_processed/s1/trial_1';

num_frames_to_use = 125;  % fixed number of frames to select
k = 3;  % KNN neighbors

% === Load Training Data ===
train_features = [];
train_labels = [];

for t = 1:length(train_paths)
    files = dir(fullfile(train_paths{t}, '*_processed.mat'));
    for i = 1:length(files)
        gesture_name = erase(files(i).name, '_processed.mat');
        data = load(fullfile(files(i).folder, files(i).name));
        processed = data.processed_frames;

        if size(processed,1) < num_frames_to_use
            fprintf('Skipping %s (not enough frames)\n', gesture_name);
            continue;
        end

        selected = processed(1:num_frames_to_use, :);
        flat = selected(:)';  % Convert to 1D

        train_features = [train_features; flat];
        train_labels = [train_labels; {gesture_name}];
    end
end

% === Load Testing Data ===
test_features = [];
test_labels = [];

test_files = dir(fullfile(test_path, '*_processed.mat'));
for i = 1:length(test_files)
    gesture_name = erase(test_files(i).name, '_processed.mat');
    data = load(fullfile(test_files(i).folder, test_files(i).name));
    processed = data.processed_frames;

    if size(processed,1) < num_frames_to_use
        fprintf('Skipping %s (not enough frames)\n', gesture_name);
        continue;
    end

    selected = processed(1:num_frames_to_use, :);
    flat = selected(:)';

    test_features = [test_features; flat];
    test_labels = [test_labels; {gesture_name}];
end

% === Train KNN ===
knn_model = fitcknn(train_features, train_labels, 'NumNeighbors', k);

% === Test ===
predicted_labels = predict(knn_model, test_features);

% === Accuracy ===
accuracy = mean(strcmp(predicted_labels, test_labels)) * 100;
fprintf('\nAccuracy: %.2f%%\n', accuracy);

% === Confusion Matrix ===
conf_mat = confusionmat(test_labels, predicted_labels);
disp('Confusion Matrix:');
%disp(conf_mat);
