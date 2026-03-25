clc; clear; close all;

% Configuration
base_path = "/home/shubham_modi/Documents/ais710/data_processed/s1_30";
train_trials = [1, 3, 4, 5, 6];  % Use all available trials for diverse training
test_trial = 2;

% Helper to extract gesture name from file
getGestureName = @(filename) erase(filename, '.mat');

% === Load Training Data ===
fprintf('\n=== Loading Training Data (Trials: %s) ===\n', num2str(train_trials));
train_features = [];
train_labels = {};
seen_gestures = containers.Map();

for trial = train_trials
    trial_path = fullfile(base_path, sprintf("Trial%d", trial));
    files = dir(fullfile(trial_path, '*.mat'));

    for f = 1:length(files)
        gesture_name = lower(strtrim(getGestureName(files(f).name)));

        % Track gesture
        if ~isKey(seen_gestures, gesture_name)
            seen_gestures(gesture_name) = true;
        end

        file_path = fullfile(trial_path, files(f).name);
        data = load(file_path);
        if ~isfield(data, 'processed_frames'), continue; end

        % Use first N-1 frames
        n_frames = min(1200, size(data.processed_frames, 1));
        valid_data = data.processed_frames(1:n_frames-1, :);

        % Add to training set
        train_features = [train_features; valid_data];
        train_labels = [train_labels; repmat({gesture_name}, size(valid_data, 1), 1)];

        % Debug
        fprintf("Train file: %-30s | Shape: %d x %d | Mean: %.2f | NaNs: %d\n", ...
            files(f).name, size(valid_data, 1), size(valid_data, 2), ...
            nanmean(valid_data(:)), sum(isnan(valid_data(:))));
    end
end

fprintf('Training samples: %d | Gestures: %d\n', size(train_features, 1), length(unique(train_labels)));

% === Train Models ===
fprintf('\n=== Training Models ===\n');
knn_model = fitcknn(train_features, train_labels, 'NumNeighbors', 5);
svm_model = fitcecoc(train_features, train_labels, 'Prior', 'uniform');

% === Load Test Data ===
fprintf('\n=== Testing on Trial %d ===\n', test_trial);
test_path = fullfile(base_path, sprintf("Trial%d", test_trial));
test_files = dir(fullfile(test_path, '*.mat'));

actual_vs_predicted = struct('KNN', {}, 'SVM', {});
correct = struct('KNN', 0, 'SVM', 0);
total = 0;

for f = 1:length(test_files)
    gesture_name = lower(strtrim(getGestureName(test_files(f).name)));

    % Filter unseen gestures
    if ~isKey(seen_gestures, gesture_name)
        fprintf('Skipping unseen gesture: %s\n', gesture_name);
        continue;
    end

    fprintf("Testing gesture: %s\n", gesture_name);

    file_path = fullfile(test_path, test_files(f).name);
    data = load(file_path);
    if ~isfield(data, 'processed_frames'), continue; end

    % Use first N-1 frames
    n_frames = min(20, size(data.processed_frames, 1));
    test_data = data.processed_frames(1:n_frames-1, :);

    fprintf("Test file: %-30s | Shape: %d x %d | Mean: %.2f\n", ...
        test_files(f).name, size(test_data, 1), size(test_data, 2), ...
        nanmean(test_data(:)));

    % ==== Prediction Logic ====

    % --- KNN: Weighted Voting ---
    [pred_knn, score_knn] = predict(knn_model, test_data);
    unique_labels_knn = unique(pred_knn);
    label_scores_knn = zeros(length(unique_labels_knn), 1);

    for i = 1:length(unique_labels_knn)
        label = unique_labels_knn{i};
        class_idx = strcmp(knn_model.ClassNames, label);
        idx = strcmp(pred_knn, label);
        label_scores_knn(i) = sum(score_knn(idx, class_idx));
    end
    [~, max_idx_knn] = max(label_scores_knn);
    final_knn = unique_labels_knn{max_idx_knn};

    % --- SVM: Majority Voting ---
    pred_svm = predict(svm_model, test_data);
    final_svm = mode(categorical(pred_svm));

    % Store & Score
    actual_vs_predicted(end+1).KNN = {gesture_name, char(final_knn)};
    actual_vs_predicted(end).SVM = {gesture_name, char(final_svm)};
    if strcmp(gesture_name, char(final_knn)), correct.KNN = correct.KNN + 1; end
    if strcmp(gesture_name, char(final_svm)), correct.SVM = correct.SVM + 1; end
    total = total + 1;
end

% === Results ===
fprintf('\n=== Accuracy Summary ===\n');
fprintf('KNN (Weighted Vote) : %.2f%%\n', (correct.KNN / total) * 100);
fprintf('SVM (Majority Vote) : %.2f%%\n', (correct.SVM / total) * 100);

% === Display Predictions ===
fprintf('\n=== Predictions Per File ===\n');
fprintf('%-25s %-25s %-25s\n', 'Gesture', 'KNN', 'SVM');
for i = 1:length(actual_vs_predicted)
    fprintf('%-25s %-25s %-25s\n', ...
        actual_vs_predicted(i).KNN{1}, ...
        actual_vs_predicted(i).KNN{2}, ...
        actual_vs_predicted(i).SVM{2});
end
