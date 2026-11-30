"""Process-local LP extension. Existing source files and default entry points stay unchanged.

Append one inequality per arrival group, summing ALL foreign destinations and
execution hours. Keep the physical-row evidence separately for the original
decoder. The original rolling kernel commits each arrival group exactly once.
"""
from contextlib import contextmanager
import inspect
import numpy as np
from scipy import sparse


class EligibilityLP:
    def __init__(self, caps, callback=None):
        self.caps = np.asarray(caps, dtype=float)
        if self.caps.ndim != 1 or not np.isfinite(self.caps).all() or np.any((self.caps < 0) | (self.caps > 1)):
            raise ValueError('Invalid eligibility caps')
        self.callback = callback
        self.extra_matrix = None
        self.extra_rhs = None

    def assemble(self, source, records, groups, group_count, *args, **kwargs):
        if len(self.caps) != source.shape[0]:
            raise ValueError('Eligibility type count differs from source')
        E, d, U, b, evidence = self.original_assemble(source, records, groups, group_count, *args, **kwargs)
        group_ids = np.column_stack(np.where(np.any(source > 1e-12, axis=2)))
        foreign = records[:, 1] != records[:, 3]
        self.foreign_candidates = np.zeros((source.shape[0], source.shape[1], source.shape[-1]), dtype=bool)
        if np.any(foreign):
            selected = group_ids[np.unique(groups[foreign])]
            self.foreign_candidates[tuple(selected.T)] = True
        self.extra_matrix, self.extra_rhs = None, None
        if np.all(self.caps == 1):
            # No redundant rows, reordering, objective changes or numerical changes.
            return E, d, U, b, evidence
        group_caps = self.caps[group_ids[:, 0]]
        eligible_rows = np.flatnonzero((group_caps < 1) & self.foreign_candidates[tuple(group_ids.T)])
        row_map = np.full(group_count, -1, dtype=int)
        row_map[eligible_rows] = np.arange(len(eligible_rows))
        columns = np.flatnonzero(foreign & (row_map[groups] >= 0))
        self.extra_matrix = sparse.csc_matrix((np.ones(len(columns)), (row_map[groups[columns]], columns)),
                                             shape=(len(eligible_rows), len(records)))
        self.extra_rhs = group_caps[eligible_rows]
        if not len(eligible_rows):
            return E, d, U, b, evidence
        return E, d, sparse.vstack((U, self.extra_matrix), format='csc'), np.r_[b, self.extra_rhs], evidence

    def failure(self, message, result, E, d, U, b, evidence, source, records, policy, options, lp_method):
        # The original diagnostic labels only physical rows. Preserve its units
        # and add eligibility diagnostics separately, rather than mislabelling
        # extra rows as network-capacity rows or masking the solver exception.
        count = len(evidence.rhs)
        error = self.original_failure(message, result, E, d, U[:count], b[:count],
                                      evidence, source, records, policy, options, lp_method)
        error.diagnostics.update(eligibility_caps=self.caps.tolist(),
                                 eligibility_extra_rows=int(U.shape[0] - count),
                                 total_inequality_rows=int(U.shape[0]))
        if result.x is not None and self.extra_matrix is not None:
            raw = np.asarray(result.x)
            if np.isfinite(raw).all():
                error.diagnostics['eligibility_excess'] = float(np.max(
                    self.extra_matrix @ np.maximum(raw, 0) - self.extra_rhs, initial=0))
        return error

    def solve(self, *args, **kwargs):
        bound = inspect.signature(self.original_solve).bind(*args, **kwargs)
        bound.apply_defaults()
        source = np.asarray(bound.arguments['source'], dtype=float)
        gpu_id = bound.arguments['gpu_id']
        self.foreign_candidates = np.zeros((source.shape[0], source.shape[1], source.shape[-1]), dtype=bool)
        result = self.original_solve(*args, **kwargs)
        frame = result['schedule']
        shares = np.zeros_like(self.foreign_candidates, dtype=float)
        total_shares = np.zeros_like(shares)
        route_gpu = np.zeros((source.shape[0], source.shape[1], source.shape[1]))
        if not frame.empty:
            k, o, t, dest = [frame[c].to_numpy(dtype=int) for c in
                             ('movable_type_id', 'source_country_id', 'source_hour', 'execution_country_id')]
            x = frame.share.to_numpy(dtype=float)
            cross = o != dest
            np.add.at(total_shares, (k, o, t), x)
            np.add.at(shares, (k[cross], o[cross], t[cross]), x[cross])
            np.add.at(route_gpu, (k[cross], o[cross], dest[cross]),
                      x[cross] * source[k[cross], o[cross], gpu_id, t[cross]])
        active = np.any(source > 1e-12, axis=2)
        excess = float(np.max(shares - self.caps[:, None, None], initial=0))
        conservation = float(np.max(abs(total_shares[active] - 1), initial=0))
        tolerance = 1e-7  # Same dimensionless assignment acceptance as original LP.
        if excess > tolerance or conservation > tolerance:
            raise RuntimeError(f'Eligibility postdecode verification failed: cap={excess}, conservation={conservation}')
        reached = active & self.foreign_candidates & (self.caps[:, None, None] < 1) & (
            abs(shares - self.caps[:, None, None]) <= tolerance)
        result['info'].update(eligibility_max_excess=excess,
                              eligibility_conservation_error=conservation,
                              eligibility_groups=int(active.sum()),
                              eligibility_foreign_candidate_groups=int(self.foreign_candidates.sum()),
                              eligibility_cap_reached_groups=int(reached.sum()))
        if self.callback:
            self.callback(source, gpu_id, result, shares, route_gpu, active, self.foreign_candidates, reached)
        return result

    @contextmanager
    def installed(self):
        import network_lp
        self.original_assemble = network_lp.assemble
        self.original_solve = network_lp._solve_network_window_once
        self.original_failure = network_lp.lp_failure
        network_lp.assemble, network_lp._solve_network_window_once, network_lp.lp_failure = (
            self.assemble, self.solve, self.failure)
        try:
            yield self
        finally:
            network_lp.assemble, network_lp._solve_network_window_once, network_lp.lp_failure = (
                self.original_assemble, self.original_solve, self.original_failure)
