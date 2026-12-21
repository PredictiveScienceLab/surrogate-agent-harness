"""Shared diagnostic layer for the surrogate-modeling skill family."""
from .metric_doctor import (  # noqa: F401
    diagnose,
    build_report,
    load_thresholds,
    render_text,
    make_finding,
    DEFAULT_THRESHOLDS,
    SCHEMA_VERSION,
)
# NOTE: the passthrough integrity probe is deliberately NOT part of this package.
# It belongs to the GATE, which must be identical across all arms and self-contained
# under evaluation/ (see tools/arm_prompts.py). Import it from
# `evaluation.passthrough_probe`, not from here.
from .deploy_smoke_test import (  # noqa: F401
    smoke_test,
)
