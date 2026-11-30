"""The four scheduling methods used in the published experiments."""
SM_METHOD = 'SM'
METHODS = {
    'JSM': 'linear_programming',
    'SM': SM_METHOD,
    'TM': 'local_time_shift_lp',
    'LI': 'local_immediate_training_overflow_constrained',
}
