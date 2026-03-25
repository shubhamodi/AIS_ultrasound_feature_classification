clc; clear; close all;

% Paths
train_trials = 1:5;
test_trial = 6;
base_path = "/home/shubham_modi/Documents/ais710/data_processed/s1";
train_features = [];
train_labels = {};

fprintf('\n=== Loading Training Data ===\n');
for trial = train_trials
    trial_path = fullfile(base_path, sprintf('trial_%d', trial));
    files = dir(fullfile(trial_path, '*_processed.mat'));
    
    for f = 1:length(files)
        file_path = fullfile(trial_path, files(f).name);
        data = load(file_path);
        if ~isfield(data, 'processed_frames'), continue; end
        gesture_data = data.processed_frames;

        [~, gesture_name, ~] = fileparts(files(f).name);
        gesture_name = erase(gesture_name, '_processed'); % remove suffix

        train_features = [train_features; gesture_data];
        train_labels = [train_labels; repmat({gesture_name}, size(gesture_data, 1), 1)];
    end
end

fprintf('Training samples: %d\n', size(train_features, 1));

% === Train KNN ===
knn_model = fitcknn(train_features, train_labels, 'NumNeighbors', 3);

% === Testing ===
fprintf('\n=== Testing on Trial 6 ===\n');
test_path = fullfile(base_path, sprintf('trial_%d', test_trial));
test_files = dir(fullfile(test_path, '*_processed.mat'));
correct = 0;
total = 0;
actual_vs_predicted = {};

for f = 1:length(test_files)
    file_path = fullfile(test_path, test_files(f).name);
    data = load(file_path);
    if ~isfield(data, 'processed_frames'), continue; end
    test_data = data.processed_frames;

    [~, gesture_name, ~] = fileparts(test_files(f).name);
    actual_label = erase(gesture_name, '_processed');

    % Predict for each row
    predicted_rows = predict(knn_model, test_data);
    final_prediction = mode(categorical(predicted_rows));
    predicted_label = char(final_prediction);

    % Save result
    actual_vs_predicted{end+1,1} = actual_label;
    actual_vs_predicted{end,2} = predicted_label;

    if strcmp(predicted_label, actual_label)
        correct = correct + 1;
    end
    total = total + 1;
end

% === Evaluation ===
accuracy = (correct / total) * 100;
fprintf('\n=== Results ===\n');
fprintf('Accuracy: %.2f%%\n', accuracy);

T = cell2table(actual_vs_predicted, 'VariableNames', {'Actual', 'Predicted'});
disp(T);
