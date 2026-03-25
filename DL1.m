clc; clear; close all;

clc; clear; close all;

% === Configuration ===
base_path = "/home/shubham_modi/Documents/ais710/data_processed/s1_30";
train_trials = [1, 3, 4, 5, 6];
test_trial = 2;
getGestureName = @(filename) erase(filename, '.mat');

% === Load Training Data ===
fprintf('\n=== Loading Training Data ===\n');
X_train = [];
Y_train = {};
seen_gestures = containers.Map();

for trial = train_trials
    trial_path = fullfile(base_path, sprintf("Trial%d", trial));
    files = dir(fullfile(trial_path, '*.mat'));

    for f = 1:length(files)
        gesture_name = lower(strtrim(getGestureName(files(f).name)));
        if ~isKey(seen_gestures, gesture_name)
            seen_gestures(gesture_name) = true;
        end

        file_path = fullfile(trial_path, files(f).name);
        data = load(file_path);
        if ~isfield(data, 'processed_frames'), continue; end

        n_frames = min(1200, size(data.processed_frames, 1));
        n_frames=190;
        valid_data = data.processed_frames(1:n_frames-1, :);

        X_train = [X_train; valid_data];
        Y_train = [Y_train; repmat({gesture_name}, size(valid_data, 1), 1)];
    end
end

% === Convert labels to categorical ===
Y_train = categorical(Y_train);

fprintf('Training samples: %d | Gestures: %d\n', size(X_train, 1), length(unique(Y_train)));

% === Reshape for CNN input ===
X_train_cnn = reshape(X_train', [616, 1, 1, size(X_train,1)]); % [features, 1, 1, samples]

% === Define CNN Model ===
layers = [
    imageInputLayer([616 1 1], 'Name', 'input', 'Normalization', 'none')

    convolution2dLayer([5 1], 16, 'Padding', 'same', 'Name', 'conv1')
    reluLayer('Name', 'relu1')
    maxPooling2dLayer([2 1], 'Stride', [2 1], 'Name', 'pool1')

    convolution2dLayer([5 1], 32, 'Padding', 'same', 'Name', 'conv2')
    reluLayer('Name', 'relu2')
    maxPooling2dLayer([2 1], 'Stride', [2 1], 'Name', 'pool2')

    fullyConnectedLayer(numel(unique(Y_train)), 'Name', 'fc')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output')
];

options = trainingOptions('adam', ...
    'MaxEpochs', 8, ...
    'MiniBatchSize', 128, ...
    'Verbose', true, ...
    'Plots', 'training-progress');

fprintf('\n=== Training CNN Model ===\n');
net = trainNetwork(X_train_cnn, Y_train, layers, options);


% === Testing ===
fprintf('\n=== Testing on Trial %d ===\n', 2);
test_path = fullfile(base_path, sprintf("Trial%d", 2));
test_files = dir(fullfile(test_path, '*.mat'));

correct = 0;
total = 0;
predictions = {};
gesture_list = unique(Y_train);  % List of gestures seen during training

for f = 1:length(test_files)
    gesture_name = lower(strtrim(getGestureName(test_files(f).name)));

    % Debug: Print gesture name being tested
    fprintf('Testing gesture: %s\n', gesture_name);

    % Ensure gesture is in the training set
    if ~ismember(gesture_name, gesture_list)
        fprintf('Skipping unseen gesture: %s\n', gesture_name);
        continue;
    end

    data = load(fullfile(test_path, test_files(f).name));
    if ~isfield(data, 'processed_frames'), continue; end

    frames = data.processed_frames;
    n_frames = min(200, size(frames, 1));  % Adjust based on available frames
    test_data = frames(1:n_frames, :);  % Use all frames (instead of n_frames-1)

    % === Reshape for CNN input: [616 × 1 × 1 × numFrames]
    test_input = permute(reshape(test_data', 616, 1, 1, []), [1 2 3 4]);

    % === Predict all frames at once
    frame_preds = classify(net, test_input);

    % === Majority vote
    final_pred = mode(frame_preds);

    % Debug: Print predictions
    fprintf("Test: %-25s | Predicted: %-25s\n", gesture_name, final_pred);

    % Accumulate results
    correct = correct + (string(final_pred) == string(gesture_name));
    total = total + 1;

    % Store predictions for later analysis
    predictions{end+1} = {gesture_name, final_pred};
end

% Debug: Print the accuracy
fprintf('\n=== CNN Accuracy: %.2f%% ===\n', (correct / total) * 100);

% Optionally print confusion matrix for further analysis
trueLabels = string(cellfun(@(x) x{1}, predictions, 'UniformOutput', false));
predLabels = string(cellfun(@(x) x{2}, predictions, 'UniformOutput', false));
figure; confusionchart(trueLabels, predLabels); title('Confusion Matrix - Trial 2');
