# Transients

**What it looks like:** a very short disturbance on top of the sine wave. An impulsive transient is a single fast spike; an oscillatory transient rings at hundreds of hertz to a few kilohertz and dies out within about a cycle.

**Causes:** lightning strikes nearby (impulsive); switching a capacitor bank in (oscillatory, a few hundred hertz to around 2 kHz is typical); switching inductive loads off; breaker restrikes.

**Effects:** insulation breakdown, damaged electronics, nuisance tripping of drives on DC-bus overvoltage. RMS and THD over a full window barely change, so a transient is easy to miss without looking at sample-by-sample or time-frequency features.

**Fixes:** surge protective devices at the service entrance and at sensitive equipment; pre-insertion resistors or synchronous closing for capacitor banks; line reactors in front of drives; good grounding and bonding.
