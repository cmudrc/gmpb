function run_gmpb_ref()
original_dir = pwd();
script_dir = fileparts(mfilename('fullpath'));
repo_root = canonicalize_file_name(fullfile(script_dir, '..', '..', '..'));
edolab_root = fullfile(repo_root, '_edolab');
artifacts_root = fullfile(repo_root, 'artifacts', 'edolab_compat');

if exist(edolab_root, 'dir') ~= 7
    error('_edolab checkout is missing. Clone EDOLAB into the repository root first.');
end

if exist(fullfile(repo_root, 'artifacts'), 'dir') ~= 7
    mkdir(fullfile(repo_root, 'artifacts'));
end

if exist(artifacts_root, 'dir') ~= 7
    mkdir(artifacts_root);
end

addpath(genpath(edolab_root), '-end');
addpath(genpath(fullfile(edolab_root, 'OctaveVersion')), '-begin');

cd(edolab_root);

case_small_boundary_probes = [
    0.0, 0.0;
   -50.0, -50.0;
    50.0, 50.0;
    50.0, 50.0;
   -25.0, 25.0;
    10.0, -10.0;
    10.0, -10.0;
    49.5, -49.5;
];

case_mid_boundary_probes = [
     0.0,   0.0,   0.0,   0.0,   0.0;
   -50.0, 50.0, -50.0, 50.0, -50.0;
    49.0,-49.0, 49.0,-49.0, 49.0;
     1.5, -2.5,  3.5, -4.5,  5.5;
     1.5, -2.5,  3.5, -4.5,  5.5;
   -12.0, 24.0,-36.0, 48.0,-24.0;
    25.0,-25.0, 12.5,-12.5,  6.25;
   -49.5,-49.0,-48.5,-48.0,-47.5;
    32.0, 16.0,  0.0,-16.0,-32.0;
];

case_highdim_boundary_probes = [
     0.0,  0.0,  0.0,  0.0,  0.0,  0.0,   0.0,   0.0,   0.0,   0.0;
     5.0, -5.0, 10.0,-10.0, 15.0,-15.0,  20.0, -20.0,  25.0, -25.0;
   -12.5, 11.5,-10.5,  9.5, -8.5,  7.5,  -6.5,   5.5,  -4.5,   3.5;
    48.0,-48.0, 46.0,-46.0, 44.0,-44.0,  42.0, -42.0,  40.0, -40.0;
     7.0, 14.0, 21.0, 28.0, 35.0, 42.0, -14.0, -21.0, -28.0, -35.0;
    -3.0,  6.0, -9.0, 12.0,-15.0, 18.0, -21.0,  24.0, -27.0,  30.0;
     9.5, -8.5,  7.5, -6.5,  5.5, -4.5,   3.5,  -2.5,   1.5,  -0.5;
   -49.0,-38.0,-27.0,-16.0, -5.0,  6.0,  17.0,  28.0,  39.0,  50.0;
    11.0, -7.0, 13.0, -9.0, 17.0,-11.0,  19.0, -13.0,  23.0, -15.0;
   -22.0, 18.0,-14.0, 10.0, -6.0,  2.0,   2.0,  -6.0,  10.0, -14.0;
    31.0, 27.0, 23.0, 19.0, 15.0, 11.0,   7.0,   3.0,  -1.0,  -5.0;
   -18.0,-12.0, -6.0,  0.0,  6.0, 12.0,  18.0,  24.0,  30.0,  36.0;
];

export_case(repo_root, artifacts_root, 'case_small_boundary', 2, 3, 3, case_small_boundary_probes);
export_case(repo_root, artifacts_root, 'case_mid_boundary', 5, 4, 4, case_mid_boundary_probes);
export_case(repo_root, artifacts_root, 'case_highdim_boundary', 10, 6, 5, case_highdim_boundary_probes);

cd(original_dir);
end

function export_case(repo_root, artifacts_root, case_id, dimension, peak_number, change_frequency, probes)
    configurable_parameters = getProConfigurableParameters_GMPB();
    configurable_parameters.Dimension.value = dimension;
    configurable_parameters.PeakNumber.value = peak_number;
    configurable_parameters.ChangeFrequency.value = change_frequency;
    configurable_parameters.EnvironmentNumber.value = ceil(rows(probes) / change_frequency);

    problem = BenchmarkGenerator_GMPB('GMPB', configurable_parameters);
    case_dir = fullfile(artifacts_root, case_id);
    if exist(case_dir, 'dir') ~= 7
        mkdir(case_dir);
    end

    metadata_path = fullfile(case_dir, 'metadata.txt');
    metadata_file = fopen(metadata_path, 'w');
    fprintf(metadata_file, 'case_id=%s\n', case_id);
    fprintf(metadata_file, 'd=%d\n', dimension);
    fprintf(metadata_file, 'm=%d\n', peak_number);
    fprintf(metadata_file, 'change_frequency=%d\n', change_frequency);
    fprintf(metadata_file, 'total_evals=%d\n', rows(probes));
    fprintf(metadata_file, 'num_environments=%d\n', configurable_parameters.EnvironmentNumber.value);
    fprintf(metadata_file, 'lb=%g\n', problem.MinCoordinate);
    fprintf(metadata_file, 'ub=%g\n', problem.MaxCoordinate);
    fclose(metadata_file);

    write_csv(fullfile(case_dir, 'probes.csv'), probes);

    expected_values = NaN(rows(probes), 1);
    env_index_by_eval = NaN(rows(probes), 1);

    for eval_index = 1:rows(probes)
        env_index = floor((eval_index - 1) / change_frequency) + 1;
        problem.Environmentcounter = env_index;
        [expected_values(eval_index), problem] = fitness_GMPB(probes(eval_index, :), problem);
        env_index_by_eval(eval_index) = env_index - 1;
    end

    write_csv(fullfile(case_dir, 'expected_values.csv'), expected_values);
    write_csv(fullfile(case_dir, 'env_index_by_eval.csv'), env_index_by_eval);

    for env_index = 1:configurable_parameters.EnvironmentNumber.value
        py_env_index = env_index - 1;
        prefix = sprintf('state_t%d_', py_env_index);
        write_csv(fullfile(case_dir, strcat(prefix, 'centers.csv')), problem.PeaksPosition(:, :, env_index));
        write_csv(fullfile(case_dir, strcat(prefix, 'heights.csv')), problem.PeaksHeight(env_index, :));
        write_csv(fullfile(case_dir, strcat(prefix, 'widths.csv')), problem.PeaksWidth(:, :, env_index));
        write_csv(fullfile(case_dir, strcat(prefix, 'theta.csv')), problem.PeaksAngle(env_index, :));
        write_csv(fullfile(case_dir, strcat(prefix, 'tau.csv')), problem.tau(env_index, :));
        write_csv(fullfile(case_dir, strcat(prefix, 'eta.csv')), problem.eta(:, :, env_index));
        write_csv(
            fullfile(case_dir, strcat(prefix, 'rotations.csv')),
            flatten_rotations(problem.RotationMatrix{env_index})
        );
    end
end

function flat_rotations = flatten_rotations(rotation_stack)
    [dimension, ~, peak_number] = size(rotation_stack);
    flat_rotations = NaN(peak_number, dimension * dimension);
    for peak_index = 1:peak_number
        flat_rotations(peak_index, :) = reshape(rotation_stack(:, :, peak_index).', 1, []);
    end
end

function write_csv(path, values)
    dlmwrite(path, values, 'precision', '%.17g');
end
