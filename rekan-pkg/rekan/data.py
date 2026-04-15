"""
rekan.data — Data preparation for REKAN training.

Converts per-subject event lists and covariates into the tensor format
required by the counting-process log-likelihood: event-time inputs,
quadrature grid with per-subject censoring masks, and trapezoidal weights.
"""

import numpy as np
import torch


def prepare_data(events_list, covariates, censoring_times, T_max=None,
                 Q=500, device='cpu'):
    """Prepare training tensors from per-subject recurrent event data.

    Parameters
    ----------
    events_list : list of array-like
        events_list[i] contains the event times for subject i.
    covariates : ndarray, shape (n,) or (n, p)
        Covariate values for each subject. For a single binary covariate
        (e.g. treatment indicator), pass shape (n,). Values should be
        in a scale suitable for the network (typically [-1, 1] or {0, 1}).
    censoring_times : ndarray, shape (n,)
        Right-censoring time C_i for each subject.
    T_max : float or None
        Maximum time horizon. If None, uses max(censoring_times).
    Q : int
        Number of quadrature intervals (Q+1 quadrature points).
    device : str
        PyTorch device ('cpu' or 'cuda').

    Returns
    -------
    z_events : Tensor (n_events, d) — scaled inputs at event times
    z_quad : Tensor (n, Q+1, d) — scaled inputs at quadrature points
    quad_weights : Tensor (n, Q+1) — trapezoidal weights with censoring
    bias_init : float — log(mean event rate), for output bias initialisation
    d : int — input dimension
    """
    n = len(events_list)
    covariates = np.asarray(covariates, dtype=np.float64)
    censoring_times = np.asarray(censoring_times, dtype=np.float64)

    if covariates.ndim == 1:
        covariates = covariates[:, np.newaxis]
    p = covariates.shape[1]
    d = 1 + p  # time + covariates

    if T_max is None:
        T_max = float(censoring_times.max())

    def scale_t(t):
        return 2.0 * t / T_max - 1.0

    # ── Event-time inputs ──
    all_t, all_cov = [], []
    for i in range(n):
        ev = np.asarray(events_list[i], dtype=np.float64)
        for te in ev:
            all_t.append(scale_t(te))
            all_cov.append(covariates[i])

    n_events = len(all_t)
    if n_events > 0:
        z_ev = np.zeros((n_events, d))
        z_ev[:, 0] = all_t
        z_ev[:, 1:] = np.array(all_cov)
        z_events = torch.tensor(z_ev, dtype=torch.float32, device=device)
    else:
        z_events = torch.zeros(0, d, dtype=torch.float32, device=device)

    # ── Quadrature grid ──
    t_q = np.linspace(0, T_max, Q + 1)
    dt = T_max / Q
    t_q_s = scale_t(t_q)

    quad_weights = np.zeros((n, Q + 1))
    for i in range(n):
        for q in range(Q + 1):
            if t_q[q] <= censoring_times[i]:
                w = 0.5 if (q == 0 or q == Q) else 1.0
                quad_weights[i, q] = w * dt
            elif q > 0 and t_q[q - 1] < censoring_times[i]:
                w = 0.5 if (q == 0 or q == Q) else 1.0
                frac = (censoring_times[i] - t_q[q - 1]) / dt
                quad_weights[i, q] = w * dt * frac

    z_quad = np.zeros((n, Q + 1, d))
    for i in range(n):
        z_quad[i, :, 0] = t_q_s
        z_quad[i, :, 1:] = covariates[i]

    z_quad = torch.tensor(z_quad, dtype=torch.float32, device=device)
    quad_weights = torch.tensor(quad_weights, dtype=torch.float32,
                                device=device)

    # Output bias init: log(mean event rate)
    total_events = sum(len(np.asarray(e)) for e in events_list)
    mean_rate = total_events / censoring_times.sum()
    bias_init = float(np.log(max(mean_rate, 1e-8)))

    return z_events, z_quad, quad_weights, bias_init, d


def load_cgd(path):
    """Load the CGD dataset from CSV.

    Parameters
    ----------
    path : str
        Path to cgd.csv (counting-process format with columns:
        id, tstart, tstop, status, treat, ...).

    Returns
    -------
    events_list : list of ndarray
    treats : ndarray, shape (n,) — 0=placebo, 1=rIFN-γ
    censoring_times : ndarray, shape (n,)
    """
    import csv
    subjects = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = int(row["id"])
            if sid not in subjects:
                treat = 1.0 if row["treat"].strip().strip('"') == "rIFN-g" \
                    else 0.0
                subjects[sid] = {"events": [], "treat": treat, "censor": 0.0}
            if int(row["status"]) == 1:
                subjects[sid]["events"].append(float(row["tstop"]))
            subjects[sid]["censor"] = max(subjects[sid]["censor"],
                                          float(row["tstop"]))

    ids = sorted(subjects.keys())
    events_list = [np.array(sorted(subjects[i]["events"])) for i in ids]
    treats = np.array([subjects[i]["treat"] for i in ids])
    censoring_times = np.array([subjects[i]["censor"] for i in ids])
    return events_list, treats, censoring_times


def load_bladder(path):
    """Load the bladder cancer dataset from CSV.

    Parameters
    ----------
    path : str
        Path to bladder_cancer_data_labeled.csv with columns:
        patient_id, treatment, initial_tumors, largest_tumor_size,
        time, event, event_number.

    Returns
    -------
    events_list : list of ndarray
    treats : ndarray, shape (n,) — 0=placebo, 1=thiotepa
    censoring_times : ndarray, shape (n,)
    """
    import csv
    subjects = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = int(row["patient_id"])
            if pid not in subjects:
                rx = int(row["treatment"])
                treat = 0.0 if rx == 1 else 1.0
                subjects[pid] = {"events": [], "treat": treat, "censor": 0.0}
            if int(row["event"]) == 1:
                subjects[pid]["events"].append(float(row["time"]))
            subjects[pid]["censor"] = max(subjects[pid]["censor"],
                                          float(row["time"]))

    ids = sorted(subjects.keys())
    events_list = [np.array(sorted(subjects[i]["events"])) for i in ids]
    treats = np.array([subjects[i]["treat"] for i in ids])
    censoring_times = np.array([subjects[i]["censor"] for i in ids])
    return events_list, treats, censoring_times
