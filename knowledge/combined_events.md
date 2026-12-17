# Combined events

**What it looks like:** two disturbances at once, for example a sag on a feeder that is already distorted by harmonics, or a capacitor switching transient on a bus full of drives.

**Causes:** in real plants disturbances rarely happen alone. A drive-heavy plant has harmonics all the time, so any sag or swell from the network arrives on top of that distortion. Capacitor banks installed to correct power factor on such a plant can both switch (transient) and resonate (harmonics).

**Effects:** the effects add up. A sag on a distorted supply is more likely to trip drives, and harmonics plus a transient can push peak voltage higher than either one alone. Classifiers that only learned single events often misclassify combined ones.

**Fixes:** treat each part separately: fix the harmonic source (filters), then deal with the event (ride-through, DVR, surge protection). Detune capacitor banks with series reactors so they do not resonate with the harmonics.
