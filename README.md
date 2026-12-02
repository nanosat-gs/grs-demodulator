<h1 align="center">
    GRS Demodulator
    <br>
</h1>

<h4 align="center">GMSK Demodulator of the SpaceLab's Ground Station.</h4>

<p align="center">
    <a href="https://github.com/spacelab-ufsc/grs-demodulator">
        <img src="https://img.shields.io/badge/status-development-green?style=for-the-badge">
    </a>
    <a href="https://github.com/spacelab-ufsc/grs-demodulator/releases">
        <img alt="GitHub commits since latest release (by date)" src="https://img.shields.io/github/commits-since/spacelab-ufsc/grs-demodulator/latest?style=for-the-badge">
    </a>
    <a href="https://github.com/spacelab-ufsc/grs-demodulator/blob/main/LICENSE">
        <img src="https://img.shields.io/badge/license-GPL3-yellow?style=for-the-badge">
    </a>
</p>

<p align="center">
    <a href="#overview">Overview</a> •
    <a href="#dependencies">Dependencies</a> •
    <a href="#installing">Installing</a> •
    <a href="#running-as-a-service-station-branch">Running</a> •
    <a href="#documentation">Documentation</a> •
    <a href="#license">License</a>
</p>

## Overview

The GRS Demodulator is a GMSK (Gaussian Minimum Shift Keying) demodulator for SpaceLab's Ground Station signal processing pipeline. It sits between the IQ Receiver and the downstream syncword detector and decoder, receiving a continuous stream of complex IQ samples and outputting a recovered bitstream.

The demodulation pipeline consists of a frequency discriminator, a Gaussian matched filter, symbol timing recovery, and hard-decision thresholding. Both modulation and demodulation are implemented, allowing the GMSK module to be used standalone for testing and simulation.

### Demodulation Pipeline

1. **Frequency Discriminator**: Extracts instantaneous frequency deviations from the phase derivative of the complex IQ samples.
   - **Residual offset tracking** (`station` branch): a slow tracker removes the leftover frequency offset (tuning error, Doppler the tuning did not correct). In the `test/bancada-rf` branch it decides where the bursts are by the envelope of the IQ (constant for 2GFSK, Rayleigh for noise), learns only during them, and holds the offset through the silence between bursts (`grs_demodulator/dc_tracker.py`; see below).
2. **Gaussian Matched Filter**: Applies a Gaussian filter matched to the BT product to reduce inter-symbol interference.
3. **Normalization**: Centers and scales the filtered signal for reliable symbol decisions.
4. **Timing Recovery**: Synchronizes the sampling instants to the symbol boundaries. Gardner in the `test/bancada-rf` branch (Mueller & Müller before; see below).
5. **Hard Decision**: Thresholds the recovered soft symbols into a binary bitstream.

## Dependencies

* [numpy](https://pypi.org/project/numpy/) (>= 2.3.5)
* [scipy](https://pypi.org/project/scipy/) (>= 1.15.2)
* [pyzmq](https://pypi.org/project/pyzmq/) (>= 25.1.1)

### Installation on Ubuntu

```
sudo apt install python3 python3-numpy python3-scipy python3-zmq
```

### Installation on Fedora

```
sudo dnf install python3 python3-numpy python3-scipy python3-zmq
```

### Installation via pip

```
pip install -r requirements.txt
```

> **Note:** `matplotlib` is required only for running the GMSK test script (`test_gmsk.py`), which plots a visual comparison of transmitted and demodulated bits. It is not needed for normal operation.

## Installing

```
python setup.py install
```

## Running as a service (`station` branch)

This is the `nanosat-gs` fork. The `station` branch (based on upstream
`fix/demod`, the ref that actually runs) turns the demodulator into a
streaming ZMQ service used by the SpaceLab ground station
([nanosat-gs/grs-station](https://github.com/nanosat-gs/grs-station)):

```
python -m grs_demodulator
```

`SIGTERM` (`docker stop`) is handled like `Ctrl+C`. An invalid configuration
aborts the boot with the full message instead of demodulating noise.

### ZMQ interface

| Direction | Default | Envelope |
|---|---|---|
| IQ in (SUB) | `tcp://localhost:5556` | One message per block, **no topic frame**, interleaved `cf32_le` (float32 I, float32 Q) — what `grs-iq-rx` publishes |
| Bits out (PUB) | `tcp://*:5555` | One message per processing window, **no topic frame**, **one byte per bit** (`0x00`/`0x01`) — what `grs-syncword-detector` consumes |

One byte per bit, rather than packed bits, because the syncword detector
searches over a `bool*`: no unpacking step and no MSB/LSB ambiguity at this
boundary.

### Configuration (environment variables)

| Variable | Default | Description |
|---|---|---|
| `GRS_DEMOD_IQ_SOURCE` | `tcp://localhost:5556` | Where to subscribe to IQ |
| `GRS_DEMOD_BITS_BIND` | `tcp://*:5555` | Where to publish bits |
| `GRS_DEMOD_SAMPLE_RATE_HZ` | `240000` | Sample rate of the IQ stream. Must match the source **exactly**: 0.08% off already loses ~65% of the packets |
| `GRS_DEMOD_BAUD` | `4800` | Symbol rate (the ground station uses 1200 for the FS-2 VHF beacon and 4800 for UHF data) |
| `GRS_DEMOD_BT` | `0.5` | Gaussian filter BT product |
| `GRS_DEMOD_WINDOW_SYMBOLS` | `2400` | Symbols per processing window (latency vs. overhead; state is kept across windows) |
| `GRS_DEMOD_DC_TRACKER` | `hold` | Residual offset tracker: `hold`, or `gate` (the previous one, which forgot the offset at every silence; kept to compare and to roll back without a rebuild). Anything else aborts the boot |
| `GRS_DEMOD_DC_TAU_S` | `hold`: 0.2 s capped at 720 symbols (0.2 at 1200 baud, 0.15 at 4800); `gate`: `0.2` | Time constant of the residual offset tracker, in seconds. For `hold` it counts signal time only |
| `GRS_DEMOD_DC_HOLD_S` | `60` | `hold` only: after this long without signal, the learned offset is discarded and the next burst starts from scratch (a new pass, or another satellite on the same chain) |
| `GRS_DEMOD_TIMING` | `gardner` | Symbol timing recovery: `gardner`, or `mm` (Mueller & Müller, the previous one; kept to compare and to roll back without a rebuild). Anything else aborts the boot |

At least 2 samples per symbol are required. When the IQ stream stops for
300 ms, the buffered partial window is processed, so the last packet of a
burst is not held back.

### Changes in the `station` branch

- Publishes the demodulated bits, with the addresses as configuration (they
  were hardcoded to `localhost`, so inside a container the demodulator
  subscribed to itself and never processed a sample).
- Streaming state across windows: discriminator, offset tracker, matched
  filter and timing recovery no longer restart at each window — packets were
  corrupted at window boundaries, and the M&M gain was ~50x too weak to track.
- Partial window processed when the IQ stream stops.
- `np.float128` → `np.longdouble` (portability) and installation outside POSIX.
- Plotting tests skipped when `matplotlib` is not installed.

### Changes in the `test/bancada-rf` branch

Bench version (RF bench of the ground station), not merged into `station`.

- **Gardner timing recovery instead of Mueller & Müller.** The M&M error is
  exactly zero on the alternating `0xAA` preamble, at any phase, so the loop
  only started correcting at the syncword. Between bursts it held its phase,
  and a burst arriving a fraction of a symbol away from the previous one lost
  isolated syncword bits. Live on the RF bench (beacon every 5 s, 32-byte
  preamble), the M&M lost 6 of 120 VHF frames and 11 of 120 UHF; the Gardner,
  0 of 240 in both chains. With the FS-2's 4-byte preamble, in simulation
  (`grs-station/tools/bancada_demod.py`), the M&M keeps 84 of 96 frames at
  4800 baud and 68 of 121 at 1200; the Gardner, all of them. The Gardner
  error uses the sample between two symbols and locks during the preamble.
  It is normalized by its own pair of samples (amplitude-independent, bounded
  to ±1) and interpolated, so half a symbol is not a fixed point of the sample
  grid. Measured: 0 of 200 frames lost from random burst phases, at 4800 and
  1200 baud, with the 4-byte preamble; same losses as the M&M at its best
  (bursts all on the same phase) down to the SNR where both fail.
  `test/test_gardner.py` fails with `GRS_DEMOD_TIMING=mm`.
- **Residual offset tracker that holds the offset between bursts** (`hold`,
  `grs_demodulator/dc_tracker.py`). The previous one (`gate`, still
  selectable with `GRS_DEMOD_DC_TRACKER=gate`) weighted the discriminator
  output by |f| < 3 nominal deviations, and ~75% of the filtered noise passed
  that gate: each silence pulled the estimate back to zero, and every burst
  started with ~10% of the offset corrected. With the FS-2's 4-byte preamble
  there was no time to relearn before the syncword: ~50 Hz of tuning error
  tolerated at 1200 baud, ~300 Hz at 4800. The new tracker:
  - decides where the signal is by the **envelope**, not by level:
    var(|y|^2)/mean(|y|^2)^2 over ~2 symbols is <= 0.035 for clean 2GFSK
    and ~0.8 for noise (threshold 0.25), and must stay below it for 6
    symbols in a row (noise never did for more than ~3 in 60 s). A
    power-floor threshold would be fooled by `grs-sdr-sim`, which scales the
    noise by the signal power in each 8192-sample block;
  - averages only signal samples: numerator and denominator freeze during
    silence, and the time constant counts signal time. From scratch, the
    estimate is the mean since the start, i.e. the preamble's on the first
    burst;
  - forgets after `GRS_DEMOD_DC_HOLD_S` (60 s) without signal, so a new pass
    or another satellite does not inherit the offset.

  Measured with `grs-station/tools/bancada_demod.py` (4-byte preamble,
  random burst phase, scrambled payload): all frames up to 600 Hz at 1200
  baud and up to at least 1000 Hz at 4800, at 20 and 10 dB SNR; the same
  with 30 s between bursts; a tuning step costs only the first burst after
  it; at low SNR, equal or better than `gate` except with exactly zero
  offset at 4800 baud and -6 dB (21 against 25 of 193 frames, where both
  lose ~88%). Known limitation: it learns from the data too, so an
  unscrambled payload biases it (`00 01 ... 3F` loses the first burst after
  a fresh start); the FS-2 scrambles (NGHam, CCSDS sequence).
  `test/test_dc_tracker.py` fails with `GRS_DEMOD_DC_TRACKER=gate`.


```
pip install -r requirements.txt pytest
pytest
```

## Documentation

The documentation of the upstream project is generated using the Sphinx tool, and it is available [here](https://spacelab-ufsc.github.io/grs-demodulator/). It does not cover the changes in the `station` branch, and the Sphinx sources are not in this repository.

### Dependencies

* Sphinx
* sphinx-rtd-theme

### Building the Documentation

```
make html
```

## License

This project is licensed under GPLv3 license.
