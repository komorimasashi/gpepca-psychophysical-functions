from run_condition_common import run_condition

run_condition(
    loader_module="load_psycho_data_2_within_participant",
    estimator_module="estimate_hyperparameters_full_marginal_likelihood",
    result_name="04_within_participant_full_marginal_likelihood",
    standardization="within participant",
    display_signs=[1.0, 1.0, -1.0],
)
