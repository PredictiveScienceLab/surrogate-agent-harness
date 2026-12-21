"""Test isolation for the evaluation gate tests.

The Layer 1 tripwire watches the `import simulator` audit event, and `evaluate.py`
imports the agent's model as the module `agent_model`. The test suite creates many
different temporary `simulator.py` / `model.py` files across files and cases. Left in
`sys.modules`, those leak across tests: a cached `simulator` import fires NO fresh
import event (so the tripwire can't see it) and a stale `agent_model` binds the wrong
code (wrong output shapes). In production this never happens — each capsule runs
`evaluate.py` in a fresh process with exactly one simulator — so this is purely an
in-process test artifact. Clear the relevant modules around every test.
"""
import sys

import pytest


def _clean_model_modules():
    for name in list(sys.modules):
        if name == "simulator" or name == "agent_model" or name.startswith("agent_model."):
            del sys.modules[name]


@pytest.fixture(autouse=True)
def _isolate_model_imports():
    _clean_model_modules()
    yield
    _clean_model_modules()
