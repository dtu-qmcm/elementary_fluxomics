#!/usr/bin/env python3
"""
Test if freeflux supports fitting multiple tracers simultaneously.

This script explores the freeflux API to determine if it's possible to:
1. Add measurements from multiple tracer experiments
2. Fit a single flux vector to all tracers simultaneously
3. How to structure the data for COMPLETE-MFA approach
"""

import sys
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"

def test_freeflux_api():
    """Test freeflux API for multi-tracer support."""
    print("=" * 70)
    print("Testing Freeflux Multi-Tracer API")
    print("=" * 70)

    try:
        from freeflux import Model
        print("\n✓ freeflux imported successfully")
    except ImportError as e:
        print(f"\n❌ freeflux import failed: {e}")
        return

    # Check freeflux version and capabilities
    import freeflux
    print(f"✓ freeflux version: {freeflux.__version__}")

    # Test 1: Create model and check fitter API
    print("\n" + "=" * 70)
    print("Test 1: Inspect Fitter API")
    print("=" * 70)

    try:
        model = Model("test_crown")
        model.read_from_file(str(MODEL_DIR / "reactions.tsv"))
        print(f"✓ Loaded model with {len(model.rxnids)} reactions")

        # Check fitter methods
        with model.fitter("ss") as fitter:
            print("\n  Fitter methods related to labeling/measurements:")

            methods = [m for m in dir(fitter) if not m.startswith('_')]
            labeling_methods = [m for m in methods if 'label' in m.lower()]
            measurement_methods = [m for m in methods if 'measure' in m.lower()]

            print(f"\n  Labeling methods:")
            for m in labeling_methods:
                print(f"    - {m}")

            print(f"\n  Measurement methods:")
            for m in measurement_methods:
                print(f"    - {m}")

            # Check method signatures
            print(f"\n  Key method signatures:")
            if hasattr(fitter, 'set_labeling_strategy'):
                import inspect
                sig = inspect.signature(fitter.set_labeling_strategy)
                print(f"    set_labeling_strategy{sig}")

            if hasattr(fitter, 'set_measured_MDV'):
                import inspect
                sig = inspect.signature(fitter.set_measured_MDV)
                print(f"    set_measured_MDV{sig}")

            if hasattr(fitter, 'set_measured_MDVs'):
                import inspect
                sig = inspect.signature(fitter.set_measured_MDVs)
                print(f"    set_measured_MDVs{sig}")

    except Exception as e:
        print(f"  ⚠️  Error: {e}")
        import traceback
        traceback.print_exc()

    # Test 2: Check if multiple labeling strategies can be set
    print("\n" + "=" * 70)
    print("Test 2: Multiple Labeling Strategies")
    print("=" * 70)

    try:
        model = Model("test_crown")
        model.read_from_file(str(MODEL_DIR / "reactions.tsv"))

        with model.fitter("ss") as fitter:
            # Try setting first labeling strategy
            print("\n  Setting first labeling strategy: [U-13C]Glc")
            fitter.set_labeling_strategy(
                "Gluc.ext",
                labeling_pattern=["111111"],
                percentage=[1.0],
                purity=[1.0],
            )
            print("    ✓ First strategy set")

            # Try setting second labeling strategy
            print("\n  Attempting to set second labeling strategy: [1,2-13C]Glc")
            fitter.set_labeling_strategy(
                "Gluc.ext",
                labeling_pattern=["110000"],
                percentage=[1.0],
                purity=[1.0],
            )
            print("    ✓ Second strategy set (may have overwritten first)")

            # Check if there's a way to add multiple strategies
            if hasattr(fitter, 'labeling_strategy'):
                print(f"\n  Current labeling_strategy attribute: {fitter.labeling_strategy}")

            if hasattr(fitter, 'get_labeling_strategy'):
                print(f"\n  Current labeling strategy: {fitter.get_labeling_strategy()}")

    except Exception as e:
        print(f"  ⚠️  Error: {e}")
        import traceback
        traceback.print_exc()

    # Test 3: Check documentation strings
    print("\n" + "=" * 70)
    print("Test 3: Method Documentation")
    print("=" * 70)

    try:
        model = Model("test_crown")
        model.read_from_file(str(MODEL_DIR / "reactions.tsv"))

        with model.fitter("ss") as fitter:
            if hasattr(fitter, 'set_labeling_strategy'):
                print("\n  set_labeling_strategy documentation:")
                if fitter.set_labeling_strategy.__doc__:
                    print(f"  {fitter.set_labeling_strategy.__doc__}")
                else:
                    print("    (No docstring available)")

            if hasattr(fitter, 'set_measured_MDV'):
                print("\n  set_measured_MDV documentation:")
                if fitter.set_measured_MDV.__doc__:
                    print(f"  {fitter.set_measured_MDV.__doc__}")
                else:
                    print("    (No docstring available)")

    except Exception as e:
        print(f"  ⚠️  Error: {e}")

    # Test 4: Conclusions
    print("\n" + "=" * 70)
    print("Conclusions")
    print("=" * 70)

    print("""
  Based on the API exploration, here are the likely scenarios:

  Scenario 1: Single labeling strategy per fitter
  ------------------------------------------------
  - Each fitter can only have ONE labeling strategy
  - set_labeling_strategy() overwrites previous calls
  - To fit multiple tracers, you would need to:
    a) Run separate fits for each tracer (sequential fitting)
    b) Then combine results somehow

  Scenario 2: Multiple EMUs with same labeling
  ---------------------------------------------
  - You can add multiple measured EMUs (set_measured_MDV multiple times)
  - But all EMUs use the SAME labeling strategy
  - This works for single tracer experiments

  Scenario 3: Custom multi-tracer implementation
  -----------------------------------------------
  - Freeflux may not support simultaneous multi-tracer fitting natively
  - Would need to implement COMPLETE-MFA manually:
    a) Run forward simulation for each tracer
    b) Calculate combined objective function (sum of SSRs)
    c) Use external optimizer (scipy.optimize, blackjax, etc.)
    d) Call freeflux simulator (not fitter) in the objective function

  Recommendation:
  ---------------
  - Check freeflux documentation/examples for multi-tracer support
  - If not natively supported, implement custom COMPLETE-MFA:
    * Use freeflux simulator for forward simulation
    * Implement custom objective function combining all tracers
    * Use scipy.optimize.minimize or similar for optimization
    * This is exactly what the paper's authors likely did
    """)


def main():
    """Main test."""
    test_freeflux_api()
    return 0


if __name__ == "__main__":
    sys.exit(main())
