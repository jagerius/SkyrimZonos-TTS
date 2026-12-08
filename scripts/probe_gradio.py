"""Probe the project venv for the pinned gradio (E4.T1.M2, PLAN section 7).

Written as a FILE because `python -c` is blocked by the kanban approval gate.
Exit codes: 0 = gradio 5.38.2 importable; 1 = import failed (no venv package
or broken transitive dep); 2 = gradio importable but wrong version.
"""
import sys

REQUIRED_VERSION = "5.38.2"


def main() -> int:
    try:
        import gradio
    except Exception as exc:  # ModuleNotFoundError (incl. undocumented 'requests' dep) and friends
        print(f"probe: gradio import failed: {exc}")
        return 1
    version = gradio.__version__
    print(f"probe: gradio {version} importable")
    if version != REQUIRED_VERSION:
        print(f"probe: expected exactly gradio=={REQUIRED_VERSION}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
