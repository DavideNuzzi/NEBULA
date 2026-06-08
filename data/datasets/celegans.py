import torch
import numpy as np
from pathlib import Path
from data.dataset import NeuralDataset
from scipy.interpolate import interp1d


def load_dataset(worm_num, first_diff=False, standardize=False, device=None):

    datapath = Path.cwd().parent.parent.parent / 'data' / \
        'datasets' / 'CElegans' / f'worm_{worm_num+1}'
    if first_diff:
        neural_datapath = datapath / 'original_data.csv'
    else:
        neural_datapath = datapath / 'original_data_neural.csv'
    labels_datapath = datapath / 'behavioural_state.csv'

    neural_data = np.genfromtxt(
        neural_datapath, delimiter=",", dtype=np.float32)
    neural_data = torch.FloatTensor(neural_data)
    if standardize:
        neural_data = (neural_data - neural_data.mean(dim=(0),
                       keepdim=True)) / neural_data.std(dim=(0), keepdim=True)

    labels_behavior = np.genfromtxt(labels_datapath, delimiter=",", dtype=str)
    behaviour_dict = {'fwd': 0, 'slow': 1, 'rev1': 2,
                      'rev2': 3, 'revsus': 4, 'dt': 5, 'vt': 6, 'nostate': 7}
    behaviour_dict_inv = {0: 'forward', 1: 'slow', 2: 'reverse 1', 3: 'reverse 2',
                          4: 'reverse sus', 5: 'dorsal turn', 6: 'ventral turn', 7: 'no state'}

    labels_behavior = [behaviour_dict[x] for x in labels_behavior]
    labels_behavior = torch.LongTensor(labels_behavior)

    dataset = NeuralDataset(neural=neural_data,
                            target_labels={'behavior': labels_behavior},
                            device=device
                            )

    features_num = neural_data.shape[1]
    num_classes = 8

    return dataset, features_num, num_classes, behaviour_dict_inv


def reconstruct_angles(eigenvectors, eigenmodes):
    # Reconstruct the original timeseries (angles)
    # Assume that the angle timeseries are sampled at 16 Hertz
    n_eigenvectors = eigenmodes.shape[1]
    original_data = np.dot(eigenvectors[:, :n_eigenvectors], eigenmodes.T)
    return original_data


def compute_segment_positions(angles, segment_length=0.01, n_segments_target=None):
    # From the angles timeseries (time, segments) reconstruct the body segment positions
    num_segments, T = angles.shape
    positions = np.zeros((T, num_segments + 1, 2))

    for i in np.arange(num_segments):
        positions[:, i+1, 0] = positions[:, i, 0] - \
            segment_length * np.cos(angles[i, :])
        positions[:, i+1, 1] = positions[:, i, 1] - \
            segment_length * np.sin(angles[i, :])

    if n_segments_target is not None:
        old_x = np.linspace(0, 1, num_segments+1)
        new_x = np.linspace(0, 1, n_segments_target+1)
        def f(x): return interp1d(old_x, x, kind='cubic',
                                  bounds_error=False, fill_value="extrapolate")(new_x)
        pos_x = np.apply_along_axis(f, axis=1, arr=positions[:, :, 0])
        pos_y = np.apply_along_axis(f, axis=1, arr=positions[:, :, 1])
        positions = np.stack([pos_x, pos_y], axis=-1)

    return positions


def position_to_kymogram(positions):
    T = positions.shape[0]
    n_angles = positions.shape[1] - 2
    angles_between_segments = np.zeros((T, n_angles))

    for i in np.arange(n_angles):
        # Get the three consecutive points
        prev_point = positions[:, i, :]
        current_point = positions[:, i + 1, :]
        next_point = positions[:, i + 2, :]

        # Calculate the vectors for the segments
        x1 = prev_point - current_point
        x2 = next_point - current_point

        # Angle calculation trick
        dot = np.einsum('ij,ij->i', x1, x2)
        det = x1[:, 0] * x2[:, 1] - x1[:, 1] * x2[:, 0]
        angles_between_segments[:, i] = np.arctan2(det, dot)

    ang_corrected = np.sign(angles_between_segments) * \
        (np.pi - np.abs(angles_between_segments))
    return ang_corrected


def behavior_to_kymogram(behavior, fps, eigenvectors, noise_std=0):

    T = len(behavior)
    eigenmodes_simulated = np.zeros((T, 5))

    omega_forward = 2 * np.pi * 0.57
    omega_slow = 2 * np.pi * 0.3
    omega_backward = 2 * np.pi * 0.5
    amplitude = 7
    phase_offset = np.pi/2

    dphi_forward = omega_forward / fps
    dphi_back = -omega_backward / fps
    dphi_slow = omega_slow / fps
    phi = 0

    for t in range(T):
        eigenmodes_simulated[t, 0] = amplitude * np.cos(phi)
        eigenmodes_simulated[t, 1] = amplitude * np.cos(phase_offset + phi)

        if behavior[t] == 0:  # forward
            phi += dphi_forward
        elif behavior[t] == 1:  # slow
            phi += dphi_slow
        elif behavior[t] in [2, 3, 4]:  # backward (rev 1, rev2, revsus)
            phi += dphi_back
        elif behavior[t] == 5:  # dorsal turn
            phi += dphi_forward
        elif behavior[t] == 6:  # ventral turn
            phi += dphi_forward
        elif behavior[t] == 7:  # no state
            continue

        phi += np.random.randn() * noise_std

    # Turns affect the third component
    eigenmodes_simulated[behavior == 5, 2] = -4
    eigenmodes_simulated[behavior == 6, 2] = 4

    # Smooth the turning
    w_seconds = 1
    w_frames = int(w_seconds * fps)
    window_gaussian = np.exp(-np.linspace(-3, 3, w_frames)**2)
    window_gaussian = window_gaussian / np.sum(window_gaussian)

    eigenmodes_simulated[:, 2] = np.convolve(
        eigenmodes_simulated[:, 2], window_gaussian, mode='same')

    # Eigenmodes to angles
    angles = reconstruct_angles(eigenvectors, eigenmodes_simulated)

    # Angles to positions
    positions = compute_segment_positions(angles, n_segments_target=25)

    # Positions to kymogram
    kymogram = position_to_kymogram(positions)

    return eigenmodes_simulated, kymogram
