clc; clear; close all;

% Define paths
train_path = "/run/media/shubham_modi/New Volume/Data/S3/Trial1";
test_path = "/run/media/shubham_modi/New Volume/Data/S3/Trial6";

% Get list of gesture files
train_files = dir(fullfile(train_path, '*.mat'));
test_files = dir(fullfile(test_path, '*.mat'));

% Function for efficient quantization (UInt8)
function QData = best_quantization(BModeData)
    min_val = min(BModeData(:));
    max_val = max(BModeData(:));
    if max_val == min_val
        QData = zeros(size(BModeData), 'uint8'); 
    else
        QData = uint8(255 * (BModeData - min_val) / (max_val - min_val)); 
    end
end

% Feature extraction function
function feature_vector = extract_features(BModeData)
    BModeData = double(BModeData(:));  
    feature_vector = [mean(BModeData), var(BModeData), skewness(BModeData), kurtosis(BModeData)];
end

% Remove static (unchanging) features
function [reduced_features, valid_features] = remove_static_features(all_gesture_data)
    data_matrix = cell2mat(all_gesture_data);  
    feature_variance = var(data_matrix, 0, 1);  
    valid_features = feature_variance > 0;  
    reduced_features = data_matrix(:, valid_features);
    fprintf('Reduced from %d to %d features.\n', size(data_matrix, 2), sum(valid_features));
end

% Load & process training data
train_features = {};
train_labels = [];

for i = 1:length(train_files)
    file_name = fullfile(train_path, train_files(i).name);
    data = load(file_name);
    [~, gesture_name, ~] = fileparts(train_files(i).name);
    
    if isfield(data, 'SMG') && isfield(data.SMG, 'BModeData')
        BModeData = best_quantization(data.SMG.BModeData);
        features = extract_features(BModeData);
        if ~isempty(features)
            train_features{end+1} = features;  
            train_labels = [train_labels; string(gesture_name)];
            fprintf('Gesture: %s | Original Features: %d\n', gesture_name, length(features));
        end
    end
end

% Convert cell to matrix & reduce static features
[train_features, valid_features] = remove_static_features(train_features);
train_labels = categorical(train_labels);

% Print reduced feature count per gesture
for i = 1:length(train_labels)
    fprintf('Gesture: %s | Reduced Features: %d\n', train_labels(i), size(train_features, 2));
end

% Apply PCA after feature selection
[coeff, train_features_pca] = pca(train_features, 'NumComponents', 3); 

% Train SVM model (multi-class)
svm_model = fitcecoc(train_features_pca, train_labels, 'Coding', 'onevsall');

% Load & process test data
test_features = {};
test_labels = [];

for i = 1:length(test_files)
    file_name = fullfile(test_path, test_files(i).name);
    data = load(file_name);
    [~, gesture_name, ~] = fileparts(test_files(i).name);
    
    if isfield(data, 'SMG') && isfield(data.SMG, 'BModeData')
        BModeData = best_quantization(data.SMG.BModeData);
        features = extract_features(BModeData);
        if ~isempty(features)
            test_features{end+1} = features;
            test_labels = [test_labels; string(gesture_name)];
            fprintf('Gesture: %s | Original Features: %d\n', gesture_name, length(features));
        end
    end
end

% Convert test data & apply feature reduction using the same mask
test_features = cell2mat(test_features);
test_features = test_features(:, valid_features); % Apply same reduction

% Print reduced feature count per test gesture
for i = 1:length(test_labels)
    fprintf('Gesture: %s | Reduced Features: %d\n', test_labels(i), size(test_features, 2));
end

test_labels = categorical(test_labels);

% Apply PCA transformation on test data
test_features_pca = test_features * coeff;

% Predict using trained SVM model
predicted_labels = predict(svm_model, test_features_pca);

% Compute accuracy
accuracy = sum(predicted_labels == test_labels) / length(test_labels) * 100;
fprintf('Accuracy: %.2f%%\n', accuracy);

% Compute confusion matrix
conf_mat = confusionmat(test_labels, predicted_labels);
disp('Confusion Matrix:');
disp(conf_mat);

% Compute precision, recall, F1-score
gesture_classes = unique([train_labels; test_labels]);
num_classes = length(gesture_classes);
precision = zeros(num_classes,1);
recall = zeros(num_classes,1);
f1_score = zeros(num_classes,1);

for i = 1:num_classes
    class = gesture_classes(i);
    tp = sum((predicted_labels == class) & (test_labels == class));
    fp = sum((predicted_labels == class) & (test_labels ~= class));
    fn = sum((predicted_labels ~= class) & (test_labels == class));
    
    precision(i) = tp / (tp + fp + eps);
    recall(i) = tp / (tp + fn + eps);
    f1_score(i) = 2 * (precision(i) * recall(i)) / (precision(i) + recall(i) + eps);
end

% Display classification report
classification_report = table(gesture_classes, precision, recall, f1_score);
disp('Classification Report:');
disp(classification_report);
