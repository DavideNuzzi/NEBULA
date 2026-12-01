"""NEBULA: NEural and Behavioral modeling through Unified LAtent dynamics."""

from nebula.data import (
    BEHAVIOR_DICT,
    BEHAVIOR_NAMES,
    CORE_NEURONS,
    FPS,
    NeuralDataset,
    Timeseries,
    behavior_to_kymogram,
    compute_segment_positions,
    load_celegans,
    load_eigenworms,
    position_to_kymogram,
    reconstruct_angles,
)
from nebula.interventions import (
    ClosedLoopStepper,
    SteeringField,
    generate_steered,
    run_closed_loop_silencing,
    train_steering,
)
from nebula.layers import (
    GaussianLayer,
    RecurrentContinuousDecoder,
    RecurrentDiscreteDecoder,
    RecurrentEncoder,
    ResidualBlock,
    Transition,
)
from nebula.model import NEBULA, build_nebula

__all__ = [
    "BEHAVIOR_DICT",
    "BEHAVIOR_NAMES",
    "CORE_NEURONS",
    "FPS",
    "NEBULA",
    "build_nebula",
    "GaussianLayer",
    "ResidualBlock",
    "RecurrentEncoder",
    "Transition",
    "RecurrentContinuousDecoder",
    "RecurrentDiscreteDecoder",
    "SteeringField",
    "train_steering",
    "generate_steered",
    "ClosedLoopStepper",
    "run_closed_loop_silencing",
    "Timeseries",
    "NeuralDataset",
    "load_celegans",
    "load_eigenworms",
    "reconstruct_angles",
    "compute_segment_positions",
    "position_to_kymogram",
    "behavior_to_kymogram",
]
