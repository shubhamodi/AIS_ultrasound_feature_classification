clc; clear; close all;

% Define paths
train_path = "/run/media/shubham_modi/New Volume/Data/S3/Trial1";
test_path = "/run/media/shubham_modi/New Volume/Data/S3/Trial6";

% Get list of gesture files
train_files = dir(fullfile(train_path, '*.mat'));
test_files = dir(fullfile(test_path, '*.mat'));

% Function to apply best quantization (Dynamic Range)
function QData = best_quantization(BModeData)
    min_val = min(BModeData(:));
    max_val = 255;
    QData = (BModeData - min_val) / (max_val - min_val); % Min-Max Normalization
end

% Feature extraction function
function feature_vector = extract_features(BModeData)
    BModeData = BModeData(:);  % Flatten to 1D
    %BModeData = BModeData(BModeData ~= 0);  % Remove zeros
    feature_vector = [mean(BModeData), var(BModeData), skewness(BModeData), kurtosis(BModeData)];
end

% Initialize feature and label storage
train_features = [];
train_labels = [];
test_features = [];
test_labels = [];

% Load and process training data
for i = 1:length(train_files)
    file_name = fullfile(train_path, train_files(i).name);
    data = load(file_name);
    [~, gesture_name, ~] = fileparts(train_files(i).name); % Extract label
    
    if isfield(data, 'SMG') && isfield(data.SMG, 'BModeData')
        BModeData = best_quantization(data.SMG.BModeData);  % Apply best quantization
        features = extract_features(BModeData);
        
        if ~isempty(features)
            train_features = [train_features; features];
            train_labels = [train_labels; string(gesture_name)];
        end
    end
end

% Convert labels to categorical
train_labels = categorical(train_labels);

% Train KNN model
knn_model = fitcknn(train_features, train_labels, 'NumNeighbors', 5);

% Load and process testing data
for i = 1:length(test_files)
    file_name = fullfile(test_path, test_files(i).name);
    data = load(file_name);
    [~, gesture_name, ~] = fileparts(test_files(i).name);
    
    if isfield(data, 'SMG') && isfield(data.SMG, 'BModeData')
        BModeData = best_quantization(data.SMG.BModeData);  % Apply same quantization
        features = extract_features(BModeData);
        
        if ~isempty(features)
            test_features = [test_features; features];
            test_labels = [test_labels; string(gesture_name)];
        end
    end
end

% Convert labels to categorical
test_labels = categorical(test_labels);

% Predict using trained KNN
predicted_labels = predict(knn_model, test_features);

% Accuracy Calculation
accuracy = sum(predicted_labels == test_labels) / length(test_labels) * 100;
fprintf('Accuracy: %.2f%%\n', accuracy);

% Confusion Matrix
conf_mat = confusionmat(test_labels, predicted_labels);
disp('Confusion Matrix:');
disp(conf_mat);

% Precision, Recall, F1-score Calculation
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

% Display Classification Report
classification_report = table(gesture_classes, precision, recall, f1_score);
disp('Classification Report:');
disp(classification_report);
