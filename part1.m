clc; clear; close all;

% Defining the paths for training and testing data
p=load("/run/media/shubham_modi/New Volume/Data/S3/Trial1/FiveFingerSpherePinch.mat")%loading just for references
b=p.SMG.BModeData(:,:,:1)
train_path = "/run/media/shubham_modi/New Volume/Data/S3/Trial1";
test_path = "/run/media/shubham_modi/New Volume/Data/S3/Trial6";

% Get list of gesture files and select only the first 5
train_files = dir(fullfile(train_path, '*.mat'));
test_files = dir(fullfile(test_path, '*.mat'));

train_files = train_files(1:2); % Taking full file currently with only 2 trials
test_files = test_files(1:2);

% Initialize training data
train_features = [];
train_labels = [];

% Function to process BModeData
function feature_vector = extract_features(BModeData)
    % Converting BModeData to 2D
    dims = ndims(BModeData);
    if dims > 2
        BModeData = reshape(BModeData, [], size(BModeData, dims)); % Reshape to 2D
    end
    
    % Flatten into a 1D vector
    BModeData = BModeData(:);
    
    % Remove zero values
    BModeData = BModeData(BModeData ~= 0);
    
    % Extract statistical features
    feature_vector = [mean(BModeData), var(BModeData), skewness(BModeData), kurtosis(BModeData)];
end

% Load and process training data
for i = 1:length(train_files)
    file_name = fullfile(train_path, train_files(i).name);
    data = load(file_name);
    
    % Extract gesture name from filename (remove .mat extension)
    [~, gesture_name, ~] = fileparts(train_files(i).name); 
    
    % Extract 'BModeData' from 'SMG' folder
    if isfield(data, 'SMG') && isfield(data.SMG, 'BModeData')
        BModeData = data.SMG.BModeData;
        
        % Extract features
        features = extract_features(BModeData);
        
        if ~isempty(features)
            train_features = [train_features; features];
            train_labels = [train_labels; string(gesture_name)];
        end
    end
end

% Ensure labels are valid before training
if isempty(train_labels)
    error('No valid training labels found. Check the data loading process.');
end

train_labels = categorical(train_labels); % Convert labels to categorical


% Convert labels to categorical before training
train_labels = categorical(train_labels);

% Train KNN model
knn_model = fitcknn(train_features, train_labels, 'NumNeighbors', 5);

% Initialize testing data
test_features = [];
test_labels = [];

% Load and process test data
for i = 1:length(test_files)
    file_name = fullfile(test_path, test_files(i).name);
    data = load(file_name);
    
    % Extract gesture name from filename (remove .mat extension)
    [~, gesture_name, ~] = fileparts(test_files(i).name);
    
    % Extract 'BModeData' from 'SMG' folder
    if isfield(data, 'SMG') && isfield(data.SMG, 'BModeData')
        BModeData = data.SMG.BModeData;
        
        % Extract features
        features = extract_features(BModeData);
        
        % Store features and label
        test_features = [test_features; features];
        test_labels = [test_labels; string(gesture_name)]; % Store gesture name as label
    end
end

% Convert labels to categorical before testing
test_labels = categorical(test_labels);

% Predict on test data
predicted_labels = predict(knn_model, test_features);

% Compute accuracy
accuracy = sum(predicted_labels == test_labels) / length(test_labels) * 100;
fprintf('Accuracy: %.2f%%\n', accuracy);

% Compute confusion matrix
conf_mat = confusionmat(test_labels, predicted_labels);
disp('Confusion Matrix:');
disp(conf_mat);

% Compute precision, recall, and F1-score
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
