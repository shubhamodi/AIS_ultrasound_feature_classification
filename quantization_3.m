clc; clear; close all;

% Define paths
train_path = "/run/media/shubham_modi/New Volume/Data/S3/Trial1";
test_path = "/run/media/shubham_modi/New Volume/Data/S3/Trial6";

% Get list of gesture files
train_files = dir(fullfile(train_path, '*.mat'));
test_files = dir(fullfile(test_path, '*.mat'));

% Function for efficient quantization (UInt16)
function QData = best_quantization(BModeData)
    min_val = min(BModeData(:));
    max_val = max(BModeData(:));
    
    % Avoid division by zero
    if max_val == min_val
        QData = zeros(size(BModeData), 'uint16'); 
    else
        QData = uint16((BModeData - min_val) / (max_val - min_val) * 65535); 
    end
end

% Feature extraction function with additional features
function feature_vector = extract_features(BModeData)
    BModeData = double(BModeData(:));  % Convert to double for calculations
    
    % Statistical Features
    mean_val = mean(BModeData);
    var_val = var(BModeData);
    skew_val = skewness(BModeData);
    kurt_val = kurtosis(BModeData);
    
    % Texture-based Features
    entropy_val = entropy(BModeData); 
    contrast_val = std(BModeData); 
    homogeneity_val = mean(abs(diff(BModeData))); 
    
    % Combine all features
    feature_vector = [mean_val, var_val, skew_val, kurt_val, entropy_val, contrast_val, homogeneity_val];
end

% Initialize feature, label, and non-zero count storage
% Initialize feature, label, and non-zero count storage
train_features = [];
train_labels = [];
train_nonzero_counts = [];  

% Load and process training data
for i = 1:length(train_files)
    file_name = fullfile(train_path, train_files(i).name);
    data = load(file_name);
    [~, gesture_name, ~] = fileparts(train_files(i).name); % Extract label
    
    if isfield(data, 'SMG') && isfield(data.SMG, 'BModeData')accuracy = sum(predicted_labels == test_labels) / length(test_labels) * 100;
fprintf('Accuracy: %.2f%%\n', accuracy);
        BModeData = best_quantization(data.SMG.BModeData);  
        features = extract_features(BModeData);
        
        % Compute non-zero elements
        nonzero_count = nnz(BModeData);
        
        if ~isempty(features)
            train_features = [train_features; features];
            train_labels = [train_labels; string(gesture_name)];
            train_nonzero_counts = [train_nonzero_counts; nonzero_count]; 
        end
    end
    fprintf('Processed Train %d/%d: %s | Non-zero elements: %d\n', i, length(train_files), gesture_name, nonzero_count);
end

% Convert labels to categorical
train_labels = categorical(train_labels);


% Apply PCA for dimensionality reduction
[coeff, score, latent, ~, explained] = pca(train_features);

% Choose number of components that retain at least 95% variance
cumulative_variance = cumsum(explained);
num_components = find(cumulative_variance >= 95, 1);

% Reduce features using only the required principal components
train_features_pca = score(:, 1:num_components);


% Print explained variance
fprintf('PCA Explained Variance (%%): \n');
disp(cumsum(explained) / sum(explained) * 100);

% Train SVM model with RBF Kernel
svm_model = fitcecoc(train_features_pca, train_labels, 'Learners', templateSVM('KernelFunction', 'rbf', 'Standardize', true));


% Initialize test data storage
test_features = [];
test_labels = [];
test_nonzero_counts = [];  

% Load and process testing data
for i = 1:length(test_files)
    file_name = fullfile(test_path, test_files(i).name);
    data = load(file_name);
    [~, gesture_name, ~] = fileparts(test_files(i).name);
    
    if isfield(data, 'SMG') && isfield(data.SMG, 'BModeData')
        BModeData = best_quantization(data.SMG.BModeData);  
        features = extract_features(BModeData);
        
        % Compute non-zero elements
        nonzero_count = nnz(BModeData);
        
        if ~isempty(features)
            test_features = [test_features; features];
            test_labels = [test_labels; string(gesture_name)];
            test_nonzero_counts = [test_nonzero_counts; nonzero_count]; 
        end
    end
    fprintf('Processed Test %d/%d: %s | Non-zero elements: %d\n', i, length(test_files), gesture_name, nonzero_count);
end

% Convert labels to categorical
test_labels = categorical(test_labels);
train_features = zscore(train_features);

% Apply PCA on test data using training transformation
test_features_pca = (test_features - mean(train_features)) * coeff;

% Predict using trained SVM
predicted_labels = predict(svm_model, test_features_pca);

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

% Display non-zero element statistics
disp('Non-zero element count per training file:');
disp(table(train_labels, train_nonzero_counts));

disp('Non-zero element count per testing file:');
disp(table(test_labels, test_nonzero_counts));
