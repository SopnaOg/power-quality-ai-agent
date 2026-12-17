# Harmonic distortion

**What it looks like:** the waveform is no longer a clean sine. The spectrum shows extra components at whole multiples of 50 Hz. Odd harmonics (3rd, 5th, 7th) are the usual ones. THD summarises them in one number.

**Causes:** non-linear loads that draw current in pulses: rectifiers, variable speed drives, LED drivers, computer power supplies, arc furnaces. A six-pulse drive mostly produces the 5th and 7th; single-phase electronics mostly produce the 3rd.

**Effects:** extra heating in transformers and cables; overloaded neutral conductors (triplen harmonics add up in the neutral); capacitor banks can resonate with the system and amplify one harmonic; meters and protection can misread.

**Fixes:** passive tuned filters (usually at the 5th or 7th); active harmonic filters; 12- or 18-pulse rectifiers; drives with an active front end; derating transformers or using K-rated transformers.
