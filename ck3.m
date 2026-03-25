clc; clear; close all;

% === Settings ===
train_trials = [1, 3,5];
test_trial = 6;
base_path = "/run/media/shubham_modi/New Volume/Data/S3";
num_gestures = 3;

% === Load Training Data ===
fprintf('=== Loading and Processing Training Data (Trials 1 and 2) ===\n');
train_features = [];
train_labels = {};

for trial = train_trials
    trial_path = fullfile(base_path, sprintf('Trial%d', trial));
    files = dir(fullfile(trial_path, '*.mat'));
    files = files(1:min(num_gestures, length(files))); % Take only 5 gestures

    for f = 1:length(files)
        file_path = fullfile(trial_path, files(f).name);
        data = load(file_path);

        if ~isfield(data, 'SMG') || ~isfield(data.SMG, 'BModeData')
            fprintf('Skipping file (missing BModeData): %s\n', files(f).name);
            continue;
        end

        BModeData = data.SMG.BModeData;
        [~, ~, ~, num_frames] = size(BModeData);
        fprintf('Processing Trial %d: %s (%d frames)\n', trial, files(f).name, num_frames);

        for i = 1:num_frames
            rgb_frame = squeeze(BModeData(:,:,:,i));
            gray = rgb2gray(rgb_frame);
            feature_vector = double(gray(:))';  % Flatten 2D grayscale to 1D
            train_features = [train_features; feature_vector];

            % Label is gesture name
            [~, gesture_name, ~] = fileparts(files(f).name);
            train_labels = [train_labels; {gesture_name}];
        end
    end
end

fprintf('Total Training Samples: %d | Feature Dimension: %d\n\n', ...
    size(train_features, 1), size(train_features, 2));

% === Load Testing Data ===
fprintf('=== Loading and Processing Testing Data (Trial 6) ===\n');
test_path = fullfile(base_path, sprintf('Trial%d', test_trial));
test_files = dir(fullfile(test_path, '*.mat'));
test_files = test_files(1:min(num_gestures, length(test_files))); % Take only 5 gestures

test_gesture_labels = {};
test_gesture_predictions = struct('KNN', [], 'SVM', [], 'LogReg', []);
correct_counts = struct('KNN', 0, 'SVM', 0, 'LogReg', 0);
total = 0;

% === Train Models ===
fprintf('\nTraining models...\n');
knn_model = fitcknn(train_features, train_labels, 'NumNeighbors', 3);
svm_model = fitcecoc(train_features, train_labels);
logreg_model = fitcecoc(train_features, train_labels, 'Learners', templateLinear('Learner', 'logistic'));


fprintf('Models trained.\n\n');

for f = 1:length(test_files)
    file_path = fullfile(test_path, test_files(f).name);
    data = load(file_path);
    if ~isfield(data, 'SMG') || ~isfield(data.SMG, 'BModeData'), continue; end

    BModeData = data.SMG.BModeData;
    [~, ~, ~, num_frames] = size(BModeData);

    all_predictions = struct('KNN', [], 'SVM', [], 'LogReg', []);
    fprintf('Testing file: %s (%d frames)\n', test_files(f).name, num_frames);

    for i = 1:num_frames
        rgb_frame = squeeze(BModeData(:,:,:,i));
        gray = rgb2gray(rgb_frame);
        feature_vector = double(gray(:))';

        all_predictions.KNN = [all_predictions.KNN; predict(knn_model, feature_vector)];
        all_predictions.SVM = [all_predictions.SVM; predict(svm_model, feature_vector)];
        all_predictions.LogReg = [all_predictions.LogReg; predict(logreg_model, feature_vector)];
    end

    [~, actual_label, ~] = fileparts(test_files(f).name);
    test_gesture_labels{end+1} = actual_label;

    % Majority vote for each model
    fields = fieldnames(all_predictions);
    for i = 1:length(fields)
        label_counts = categorical(all_predictions.(fields{i}));
        final_pred = char(mode(label_counts));
        test_gesture_predictions.(fields{i}){end+1} = final_pred;

        if strcmp(final_pred, actual_label)
            correct_counts.(fields{i}) = correct_counts.(fields{i}) + 1;
        end
    end
    total = total + 1;
end

% === Final Results ===
fprintf('\n=== Evaluation Summary ===\n');
fprintf('Total Test Gesture Files: %d\n', total);

fields = fieldnames(test_gesture_predictions);
for i = 1:length(fields)
    accuracy = (correct_counts.(fields{i}) / total) * 100;
    fprintf('%s Accuracy: %.2f%%\n', fields{i}, accuracy);
end

% Show actual vs predicted
T = table(test_gesture_labels', ...
          test_gesture_predictions.KNN', ...
          test_gesture_predictions.SVM', ...
          test_gesture_predictions.LogReg', ...
          'VariableNames', {'Actual', 'KNN', 'SVM', 'LogisticRegression'});
disp(T);
