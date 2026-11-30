"""Complete-input batches with continuous arrival times and hourly decisions."""
import math
import numpy as np
import pandas as pd

PROTOCOL = 'fixed_gpu_bandwidth_complete_input_hourly_lp_v4'


def harmonic_capacity(compute_rate, transfer_rate, elapsed):
    if compute_rate <= 0 or transfer_rate <= 0 or elapsed <= 0:
        return 0.
    return elapsed / (1 / compute_rate + 1 / transfer_rate)


def interval_bytes(result, reserved, country, begin, end, rate):
    for hour in range(max(0, math.floor(begin)), min(result.shape[1], math.ceil(end))):
        overlap = max(0., min(end, hour + 1.) - max(begin, float(hour)))
        if overlap > 0:
            result[country, hour] += rate * overlap
            reserved[country, hour] += rate


def decode(source, assignments, propagation_h, q, mode, gpu_id, *, retain_transfer_details=True):
    """Each record is ONE original (type, origin, release, destination, hour) assignment.

    Its entire share*volume arrives before any of its computation. There are
    no arriving/streaming subshares. The fixed-rate reservation starts at release;
    reserving every intervening hour is sufficient for shared-port feasibility.
    """
    K, C, R, H = source.shape
    load, reserved = np.zeros_like(source), np.zeros((C, R, H))
    sent, received = np.zeros((C, H)), np.zeros((C, H))
    out_reserved, in_reserved = np.zeros((C, H)), np.zeros((C, H))
    records, transfers = [], []
    max_time_error = 0.
    for task, origin, release, destination, hour, share, compute_rate, transfer_rate in assignments:
        if share <= 0:
            continue
        demand = source[task, origin, :, release]
        cross = origin != destination
        lag = float(propagation_h[origin, destination]) if cross and mode != 'no_network' else 0.
        volume = float(q[task] * demand[gpu_id]) if cross and mode == 'finite' else 0.
        send_end = float(release)
        if volume > 0:
            if min(compute_rate, transfer_rate) <= 0:
                raise RuntimeError('Positive batch lacks a positive reserved service rate')
            # The common LP fixes transfer service per unit GPU work before optimization.
            # Never adjust the selected rate to exploit later carbon prices.
            send_end = release + share / transfer_rate
        ready = send_end + lag if cross else float(release)
        begin = max(float(hour), ready)
        if compute_rate <= 0:
            raise RuntimeError('Positive batch lacks compute capacity')
        end = begin + share / compute_rate
        max_time_error = max(max_time_error, end - (hour + 1), ready - begin)
        if end > hour + 1 + 1e-5:
            raise RuntimeError(f'Complete-input batch misses its execution hour by {end-hour-1:.6g} h')
        load[task, destination, :, hour] += demand * share
        reserved[destination, :, hour] += demand * compute_rate
        if volume > 0:
            rate = volume * transfer_rate
            interval_bytes(sent, out_reserved, origin, release, send_end, rate)
            interval_bytes(received, in_reserved, destination, release + lag, ready, rate)
            if retain_transfer_details:
                transfers.append(dict(movable_type_id=task, source_country_id=origin, source_hour=release,
                    execution_country_id=destination, execution_hour=hour, share=share,
                    input_gb=volume * share, reserved_gb_per_hour=rate,
                    send_start_h=float(release), send_end_h=send_end,
                    arrival_start_h=release + lag, input_complete_h=ready,
                    execution_start_h=begin, execution_end_h=end))
        records.append(dict(movable_type_id=task, movable_task_type=('training', 'offline_inference')[task],
            source_country_id=origin, source_hour=release, execution_country_id=destination,
            execution_hour=hour, execution_slot=hour, delay_hours=hour-release, share=share,
            input_complete_h=ready, execution_start_h=begin, execution_end_h=end,
            input_gb=volume*share, compute_fraction_rate_per_hour=compute_rate))
    return dict(load=load, reserved_resource_hours=reserved, schedule=pd.DataFrame(records),
        transfers=pd.DataFrame(transfers), out_gb=sent, in_gb=received,
        reserved_out_gb=out_reserved, reserved_in_gb=in_reserved,
        time_error_h=max_time_error)
