"""Data preprocessing and data analysis for the Cajal-Retzius / CA1 paper.

From raw recordings to the numbers, one module per subject:

    paths            where data and output are
    nwb_conversion   Open Ephys recordings and DeepLabCut tracking to NWB, LFP extraction, quality metrics
    unit_tables      one unit table per session
    layers           ripple channel, depth of the units, deep and superficial cells
    cell_types       cell types and speed scores
    spatial          rate maps, fields, spatial scores; the place-cell measures
    place_fields     theta phase precession; firing inside and outside the field
    lfp              power, gamma events, theta-gamma coupling, theta-cycle averages
    spike_gamma      phase locking of spikes to gamma
    behaviour        locomotion in the open field
    statistics       mixed-effects models and the rows of the statistics table
    pipeline         the steps above for every session A recording, from the NWB files to the tables

A module holds steps: ``python -m cr_ca1_analysis.<module>`` lists them and
``python -m cr_ca1_analysis.<module> <step>`` runs one. Importing a module runs nothing.

The two entry points of the conversion, :func:`test_qmnwb` (checks before the
conversion) and :func:`run_qmnwb` (the conversion itself), are exposed lazily so
that ``import cr_ca1_analysis`` does not need the heavy optional dependencies.
"""

__version__ = "0.1.0"

__all__ = ["__version__", "command_line", "run_qmnwb", "test_qmnwb"]


def __getattr__(name):
    if name in ("run_qmnwb", "test_qmnwb"):
        from cr_ca1_analysis.nwb_conversion import run_qmnwb, test_qmnwb

        return {"run_qmnwb": run_qmnwb, "test_qmnwb": test_qmnwb}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def command_line(module, arguments=None):
    """Run one step of a module, or list its steps; returns the exit status.

    ``python -m cr_ca1_analysis.<module> <step> [arguments]`` calls ``run_<step>()`` of that
    module. The arguments after the step are left in ``sys.argv`` for the step. A module that
    names a ``DEFAULT_STEP`` runs that step when the first argument is not a step:
    ``python -m cr_ca1_analysis.pipeline [arguments]``.
    """
    import importlib
    import sys

    loaded = importlib.import_module(f"{__name__}.{module}")
    arguments = sys.argv[1:] if arguments is None else list(arguments)
    default = getattr(loaded, "DEFAULT_STEP", None)
    if default is not None and (not arguments or arguments[0] not in loaded.STEPS):
        arguments = [default] + arguments
    if not arguments or arguments[0] in ("-h", "--help"):
        print(f"usage: python -m {loaded.__name__} <step> [arguments]")
        print("steps:")
        for step in loaded.STEPS:
            print(f"  {step}")
        return 0
    step = arguments[0]
    if step not in loaded.STEPS:
        print(f"{loaded.__name__} has no step {step!r}; its steps are: {', '.join(loaded.STEPS)}",
              file=sys.stderr)
        return 2
    sys.argv = [f"{loaded.__name__} {step}"] + arguments[1:]
    getattr(loaded, f"run_{step}")()
    return 0
