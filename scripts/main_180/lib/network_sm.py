"""SM is a restriction of the common LP, not a greedy routing heuristic."""
from network_lp import solve_network_window

SM_PROTOCOL = {
    'name': 'common_lp_first_ready_hour_v4',
    'algorithm': 'same_LP_as_JSM_with_first_ready_hour_options',
    'routing': 'joint_carbon_optimization_same_as_JSM',
    'bandwidth': 'fixed_per_GPU_guarantee_same_as_JSM',
    'timing': 'first_hour_containing_complete_input_arrival',
    'capacity_shortage': 'reduce_this_route_or_choose_other_destination_or_local',
    'compute_queue_after_ready_hour': False,
    'voluntary_post_ready_wait': False,
}


def solve_sm_window(*args, **options):
    options['policy'] = 'sm'
    result = solve_network_window(*args, **options)
    routes = (result['schedule'].copy() if options.get('retain_transfer_details', True)
              else result['schedule'].iloc[:0])
    if not routes.empty:
        routes['heuristic'] = False
        routes['sm_protocol'] = SM_PROTOCOL['name']
    result['routes'] = routes
    result['info'].update(sm_protocol=SM_PROTOCOL['name'], heuristic=False)
    return result
