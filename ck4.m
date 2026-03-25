clc; clear; close all;

% Configuration
base_path = "/home/shubham_modi/Documents/ais710/data_processed/s1";
train_trials = [1, 2,3,6,5];

test_trial = 4;
max_gestures = 1;

% Helper to extract gesture name
getGestureName = @(filename) erase(erase(filename, '_processed.mat'), '.mat');

% === Load Training Data ===
fprintf('\n=== Loading Training Data (Trials 1 & 2) ===\n');
train_features = [];
train_labels = {};
seen_gestures = containers.Map();

for trial = train_trials
    trial_path = fullfile(base_path, sprintf("trial_%d", trial));
    files = dir(fullfile(trial_path, '*_processed.mat'));

    for f = 1:length(files)
        if length(seen_gestures) >= max_gestures && ~isKey(seen_gestures, getGestureName(files(f).name))
            continue;
        end

        gesture_name = getGestureName(files(f).name);
        if ~isKey(seen_gestures, gesture_name)
            seen_gestures(gesture_name) = true;
        end

        file_path = fullfile(trial_path, files(f).name);
        data = load(file_path);
        if ~isfield(data, 'processed_frames'), continue; end

        train_features = [train_features; data.processed_frames];
        train_labels = [train_labels; repmat({gesture_name}, size(data.processed_frames, 1), 1)];
    end
end

fprintf('Training samples: %d | Gestures: %d\n', size(train_features, 1), length(unique(train_labels)));

% === Train Models ===
fprintf('\n=== Training Models ===\n');
knn_model = fitcknn(train_features, train_labels, 'NumNeighbors', 30);
svm_model = fitcecoc(train_features, train_labels);
%fprintf('Training Logistic Regression...\n');
t = templateLinear('Learner', 'logistic');
%logreg_model = fitcecoc(train_features, train_labels, 'Learners', t);


% === Load Test Data ===
fprintf('\n=== Testing on Trial 6 ===\n');
test_path = fullfile(base_path, sprintf("trial_%d", test_trial));
test_files = dir(fullfile(test_path, '*_processed.mat'));
actual_vs_predicted = struct('KNN', {}, 'SVM', {}, 'LogReg', {});
correct = struct('KNN', 0, 'SVM', 0, 'LogReg', 0);
total = 0;

for f = 1:length(test_files)
    gesture_name = getGestureName(test_files(f).name);
    if ~isKey(seen_gestures, gesture_name), continue; end

    file_path = fullfile(test_path, test_files(f).name);
    data = load(file_path);
    if ~isfield(data, 'processed_frames'), continue; end

    test_data = data.processed_frames;

    % Predict with each model
    pred_knn = predict(knn_model, test_data);
    pred_svm = predict(svm_model, test_data);
    %pred_log = predict(logreg_model, test_data);

    % Majority vote
    final_knn = mode(categorical(pred_knn));
    final_svm = mode(categorical(pred_svm));
    %final_log = mode(categorical(pred_log));

    actual_vs_predicted(end+1).KNN = {gesture_name, char(final_knn)};
    actual_vs_predicted(end).SVM = {gesture_name, char(final_svm)};
    %actual_vs_predicted(end).LogReg = {gesture_name, char(final_log)};

    if strcmp(gesture_name, char(final_knn)), correct.KNN = correct.KNN + 1; end
    if strcmp(gesture_name, char(final_svm)), correct.SVM = correct.SVM + 1; end
    %if strcmp(gesture_name, char(final_log)), correct.LogReg = correct.LogReg + 1; end

    total = total + 1;
end

% === Results ===
fprintf('\n=== Accuracy Summary ===\n');
fprintf('KNN    : %.2f%%\n', (correct.KNN / total) * 100);
fprintf('SVM    : %.2f%%\n', (correct.SVM / total) * 100);
%fprintf('LogReg : %.2f%%\n', (correct.LogReg / total) * 100);

% Display comparison
fprintf('\n=== Predictions ===\n');
fprintf('  Gesture\t\tKNN\t\tSVM\t\tLogReg\n');
for i = 1:length(actual_vs_predicted)
    fprintf('%-20s %-20s %-20s %-20s\n', ...
        actual_vs_predicted(i).KNN{1}, ...
        actual_vs_predicted(i).KNN{2}, ...
        actual_vs_predicted(i).SVM{2});
        %actual_vs_predicted(i).LogReg{2});
end
