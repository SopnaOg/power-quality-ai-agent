# Voltage notching

**What it looks like:** short, repeating dips cut into the waveform, six per cycle for a six-pulse converter. Each notch lasts a fraction of a millisecond. The spectrum shows energy at high harmonics, and the sample-to-sample jump is large.

**Causes:** commutation in thyristor or diode rectifiers: for a brief moment two phases conduct together, which shorts them through the source impedance and pulls the voltage down.

**Effects:** extra zero crossings that confuse timing circuits and clocks; interference with other electronics on the same bus; possible stress on capacitors and filters from the high-frequency content.

**Fixes:** line reactors or an isolation transformer in front of the converter to increase commutation impedance; keep other sensitive loads on a separate supply; check notch depth against the (approximate) IEEE 519 guidance.
