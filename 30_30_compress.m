clc; clear;

source_root = '/run/media/shubham_modi/New Volume/Data/S1';
target_root = '/home/shubham_modi/Documents/ais710/data_processed';

num_trials = 6;
group_size = 30;

for trial_num = 1:num_trials
    trial_name = sprintf('Trial%d', trial_num);
    source_dir = fullfile(source_root, trial_name);
    target_dir = fullfile(target_root, trial_name);
    
    if ~exist(target_dir, 'dir')
        mkdir(target_dir);
        fprintf('Created directory: %s\n', target_dir);
    end

    mat_files = dir(fullfile(source_dir, '*.mat'));
    
    for file_idx = 1:length(mat_files)
        file_name = mat_files(file_idx).name;
        file_path = fullfile(source_dir, file_name);
        fprintf('Processing file: %s\n', file_path);

        data = load(file_path);
        bmode = data.SMG.BModeData; % Dimensions: [H, W, 3, N]
        [H, W, ~, N] = size(bmode);

        fprintf('Original frame size (HxW): %d x %d\n', H, W);

        % Pre-check dimensions using first frame
        rgb_frame = double(bmode(:, :, :, 1));
        gray_frame = 0.2989 * rgb_frame(:, :, 1) + ...
                     0.5870 * rgb_frame(:, :, 2) + ...
                     0.1140 * rgb_frame(:, :, 3);

        % Column reduction
        num_col_groups = ceil(W / group_size);
        col_reduced = zeros(H, num_col_groups);
        for i = 1:num_col_groups
            start_col = (i - 1) * group_size + 1;
            end_col = min(i * group_size, W);
            col_reduced(:, i) = mean(gray_frame(:, start_col:end_col), 2);
        end
        fprintf('After column grouping: %d x %d\n', size(col_reduced, 1), size(col_reduced, 2));

        % Row reduction
        num_row_groups = ceil(H / group_size);
        row_reduced = zeros(num_row_groups, num_col_groups);
        for i = 1:num_row_groups
            start_row = (i - 1) * group_size + 1;
            end_row = min(i * group_size, H);
            row_reduced(i, :) = mean(col_reduced(start_row:end_row, :), 1);
        end
        fprintf('After row grouping: %d x %d\n', size(row_reduced, 1), size(row_reduced, 2));

        % Flattened size
        flattened_len = num_row_groups * num_col_groups;
        fprintf('Final flattened feature length per frame: %d\n', flattened_len);

        % Initialize processed data storage
        processed_frames = zeros(N, flattened_len);

        for frame_idx = 1:N
            rgb_frame = double(bmode(:, :, :, frame_idx));
            gray_frame = 0.2989 * rgb_frame(:, :, 1) + ...
                         0.5870 * rgb_frame(:, :, 2) + ...
                         0.1140 * rgb_frame(:, :, 3);

            % Column reduction
            col_reduced = zeros(H, num_col_groups);
            for i = 1:num_col_groups
                start_col = (i - 1) * group_size + 1;
                end_col = min(i * group_size, W);
                col_reduced(:, i) = mean(gray_frame(:, start_col:end_col), 2);
            end

            % Row reduction
            row_reduced = zeros(num_row_groups, num_col_groups);
            for i = 1:num_row_groups
                start_row = (i - 1) * group_size + 1;
                end_row = min(i * group_size, H);
                row_reduced(i, :) = mean(col_reduced(start_row:end_row, :), 1);
            end

            % Flatten
            flattened = reshape(row_reduced.', 1, []);
            processed_frames(frame_idx, :) = flattened;
        end

        % Save
        save_path = fullfile(target_dir, file_name);
        save(save_path, 'processed_frames');
        fprintf('Saved processed data to: %s\n\n', save_path);
    end
end

fprintf('All trials processed and saved successfully!\n');
