clc; clear; close all;

% Input paths
base_input_path = "/run/media/shubham_modi/New Volume/Data/S3";
train_trials = 1;
test_trial = 6;
num_gestures_to_use = 3;

train_features = [];
train_labels = {};


fprintf('\n=== Loading and Processing Training Data (Trials 1 to 5) ===\n');
for trial = train_trials
    trial_path = fullfile(base_input_path, sprintf('Trial%d', trial));
    files = dir(fullfile(trial_path, '*.mat'));
    
    % Sort and pick only first N files (gesture samples)
    files = sort({files.name});
    files = files(1:min(num_gestures_to_use, length(files)));

    fprintf('-> Trial %d: Taking first %d gesture files\n', trial, length(files));
    
    for f = 1:length(files)
        file_path = fullfile(trial_path, files{f});
        data = load(file_path);

        if ~isfield(data, 'SMG') || ~isfield(data.SMG, 'BModeData')
            fprintf('   Skipping %s (missing BModeData)\n', files{f});
            continue;
        end

        BModeData = data.SMG.BModeData;
        [~, ~, ~, num_frames] = size(BModeData);
        [~, gesture_name, ~] = fileparts(files{f});

        fprintf('   - %s: %d frames\n', gesture_name, num_frames);

        for i = 1:num_frames
            frame_rgb = squeeze(BModeData(:,:,:,i));
            gray = rgb2gray(frame_rgb);
            feature_vector = gray(:)';

            train_features = [train_features; feature_vector];
            train_labels = [train_labels; {gesture_name}];
        end
    end
end

fprintf('\n=== Training Summary ===\n');
fprintf('Total training samples: %d\n', size(train_features, 1));
fprintf('Feature vector dimension: %d\n', size(train_features, 2));
fprintf('Training the KNN model (k=3)...\n');

% === Train KNN ===
knn_model = fitcknn(train_features, train_labels, 'NumNeighbors', 3);
fprintf('Training complete.\n');

% === Testing ===
fprintf('\n=== Testing on Trial 6 (First %d Gestures) ===\n', num_gestures_to_use);
test_path = fullfile(base_input_path, sprintf('Trial%d', test_trial));
test_files_all = dir(fullfile(test_path, '*.mat'));
test_files = sort({test_files_all.name});
test_files = test_files(1:min(num_gestures_to_use, length(test_files)));

correct = 0;
total = 0;
actual_vs_predicted = {};

for f = 1:length(test_files)
    file_path = fullfile(test_path, test_files{f});
    data = load(file_path);

    if ~isfield(data, 'SMG') || ~isfield(data.SMG, 'BModeData')
        fprintf('Skipping %s (missing BModeData)\n', test_files{f});
        continue;
    end

    BModeData = data.SMG.BModeData;
    [~, ~, ~, num_frames] = size(BModeData);
    [~, gesture_name, ~] = fileparts(test_files{f});
    actual_label = gesture_name;

    fprintf('-> Testing %s (%d frames)... ', actual_label, num_frames);

    sample_features = [];
    for i = 1:num_frames
        frame_rgb = squeeze(BModeData(:,:,:,i));
        gray = rgb2gray(frame_rgb);
        feature_vector = gray(:)';
        sample_features = [sample_features; feature_vector];
    end

    predicted_rows = predict(knn_model, sample_features);
    final_prediction = mode(categorical(predicted_rows));
    predicted_label = char(final_prediction);

    actual_vs_predicted{end+1,1} = actual_label;
    actual_vs_predicted{end,2} = predicted_label;

    if strcmp(predicted_label, actual_label)
        correct = correct + 1;
        fprintf('Correct\n');
    else
        fprintf('Wrong (Predicted: %s)\n', predicted_label);
    end

    total = total + 1;
end

% === Evaluation ===
accuracy = (correct / total) * 100;

fprintf('\n=== Final Results ===\n');
fprintf('Total test files: %d\n', total);
fprintf('Correct predictions: %d\n', correct);
fprintf('Accuracy: %.2f%%\n', accuracy);

T = cell2table(actual_vs_predicted, 'VariableNames', {'Actual', 'Predicted'});
disp(T);
