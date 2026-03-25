clc; clear; close all;

% Define Data Path
trial_train = "/run/media/shubham_modi/New Volume/Data/S3/Trial1";

% Select 5 Gestures Dynamically
gesture_list = get_gesture_list(trial_train, 5);
fprintf("✅ Selected Gestures: \n");
disp(gesture_list);

% Initialize Struct to Store Data
raw_data = struct();
time_frame = 198;  % Extract the 198th time frame

% Load Raw Data for 198th Time Frame & 1 RGB Channel (Red)
for i = 1:length(gesture_list)
    gesture_name = gesture_list{i};
    file_path = fullfile(trial_train, gesture_name + ".mat");
    fprintf(" Loading: %s\n", gesture_name);

    % Load .mat File
    mat_contents = load(file_path);

    % Extract BModeData from SMG Folder
    if isfield(mat_contents, 'SMG') && isfield(mat_contents.SMG, 'BModeData')
        bmode_data = mat_contents.SMG.BModeData;  

        % Check if Time Frame 198 Exists
        if size(bmode_data, 4) >= time_frame
            % Extract 198th Time Frame
            b = bmode_data(:, :, :, time_frame);

            % Extract Red Channel (1st Channel)
            c = b(:, :, 1);  % Shape: [H, W]

            % Store in Struct
            raw_data.(gesture_name) = c;
            fprintf("✅ Extracted. Size: %s\n", mat2str(size(c)));
        else
            fprintf("⚠️ Warning: Time frame %d missing in %s, skipping...\n", time_frame, gesture_name);
        end
    else
        fprintf("⚠️ Warning: BModeData missing in %s, skipping...\n", gesture_name);
    end
end

fprintf("\n🎯 Data extraction complete! Raw data stored in `raw_data` struct.\n");
