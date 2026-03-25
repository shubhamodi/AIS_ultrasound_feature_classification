clc; clear; close all;
function gesture_list = get_gesture_list(folder_path, num_gestures)
    % Get a list of all .mat files in the trial folder
    mat_files = dir(fullfile(folder_path, '*.mat'));
    
    % Extract only the gesture names (remove .mat extension)
    all_gestures = arrayfun(@(x) erase(x.name, '.mat'), mat_files, 'UniformOutput', false);
    
    % Shuffle and pick only 'num_gestures' gestures
    rng('shuffle'); % Ensures randomness each time
    num_available = length(all_gestures);
    num_to_pick = min(num_gestures, num_available); % In case less than 5 exist
    gesture_list = all_gestures(randperm(num_available, num_to_pick));
end


% Define Data Paths
trial_train = "/run/media/shubham_modi/New Volume/Data/S3/Trial1";
trial_test = "/run/media/shubham_modi/New Volume/Data/S3/Trial6";

% Select 5 Gestures Dynamically
gesture_list = get_gesture_list(trial_train, 5);
fprintf("✅ Selected Gestures: \n");
disp(gesture_list);

% Load and Preprocess Training Data
fprintf("\n🔹 Loading Training Data from: %s\n", trial_train);
[train_data, train_labels, max_feature_length] = load_and_preprocess(trial_train, gesture_list);

% Load and Preprocess Testing Data
fprintf("\n🔹 Loading Testing Data from: %s\n", trial_test);
[test_data, test_labels, ~] = load_and_preprocess(trial_test, gesture_list, max_feature_length);

% Train KNN Model
k = 3;  % Number of Neighbors
Mdl = fitcknn(train_data, train_labels, 'NumNeighbors', k);
fprintf("\n🚀 KNN Model Trained!\n");

% Predict and Evaluate
% Predict using the trained model
predicted_labels = predict(Mdl, test_data);

% Calculate accuracy correctly
accuracy = sum(strcmp(predicted_labels, test_labels)) / length(test_labels);

fprintf("Model accuracy: %.2f%%\n", accuracy * 100);

fprintf("\n🎯 Model Accuracy: %.2f%%\n", accuracy * 100);

%% ===================== Helper Functions ===================== %%
function [data_matrix, label_vector, max_length] = load_and_preprocess(folder_path, gesture_list, max_length)
    data_matrix = [];
    label_vector = [];
    time_frame = 100; % Extract 100th Time Frame
    feature_vectors = {};  % Store unprocessed feature vectors
    
    for i = 1:length(gesture_list)
        gesture_name = gesture_list{i};
        file_path = fullfile(folder_path, gesture_name + ".mat");
        fprintf("\n📂 Processing: %s\n", gesture_name);

        % Load .mat File
        mat_contents = load(file_path);

        % Extract BModeData from SMG
        if isfield(mat_contents, 'SMG') && isfield(mat_contents.SMG, 'BModeData')
            bmode_data = mat_contents.SMG.BModeData; 

            % Check if 198th Time Frame Exists
            if size(bmode_data, 4) >= time_frame
                % Extract 198th Time Frame
                frame_data = squeeze(bmode_data(:, :, :, time_frame)); % [H, W, 3]
                
                % Convert to Grayscale
                gray_data = 0.2989 * frame_data(:, :, 1) + 0.5870 * frame_data(:, :, 2) + 0.1140 * frame_data(:, :, 3);
                
                % Flatten to 1D
                feature_vector = gray_data(:); 
                
                % Store Feature Vector
                feature_vectors{end+1} = feature_vector;
                label_vector = [label_vector; {gesture_name}];

                fprintf("✅ Processed. Feature Length: %d\n", length(feature_vector));
            else
                fprintf("⚠️ Time Frame %d missing in %s, skipping...\n", time_frame, gesture_name);
            end
        else
            fprintf("⚠️ BModeData missing in %s, skipping...\n", gesture_name);
        end
    end

    % Normalize Feature Vector Lengths
    if nargin < 3  % If max_length is not provided (for training)
        max_length = max(cellfun(@length, feature_vectors));
    end
    data_matrix = pad_feature_vectors(feature_vectors, max_length);
end

function padded_matrix = pad_feature_vectors(feature_vectors, max_length)
    % Pad or truncate feature vectors to the same length
    num_samples = length(feature_vectors);
    padded_matrix = zeros(num_samples, max_length);
    
    for i = 1:num_samples
        vec = feature_vectors{i};
        vec_length = length(vec);

        if vec_length < max_length
            % Pad with zeros
            padded_matrix(i, :) = [vec; zeros(max_length - vec_length, 1)];
        else
            % Truncate
            padded_matrix(i, :) = vec(1:max_length);
        end
    end
end
