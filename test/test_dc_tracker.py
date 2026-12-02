#
#  test_dc_tracker.py
#
#  Copyright The GRS Demodulator Contributors.
#
#  This file is part of GRS Demodulator.
#
#  GRS Demodulator is free software; you can redistribute it
#  and/or modify it under the terms of the GNU General Public License as
#  published by the Free Software Foundation, either version 3 of the
#  License, or (at your option) any later version.
#
#  GRS Demodulator is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public
#  License along with GRS Demodulator; if not, see <http://www.gnu.org/licenses/>.
#
#

"""
Regressão da tolerância a erro de sintonia que caiu com o preâmbulo de 4 bytes.

O rastreador de desvio de antes (`gate`) esquecia o desvio a cada silêncio
entre rajadas: o portão do discriminador deixava passar ~75% do ruído
filtrado, e cada rajada começava com ~10% do desvio corrigido. Com 32 bytes
de preâmbulo dava tempo de reaprender antes do syncword; com os 4 do FS-2,
não. A 1200 baud a estação ficava íntegra só até ~50 Hz de erro.

Os testes de rajadas com desvio falham com o de antes e passam com o `hold`:

    GRS_DEMOD_DC_TRACKER=gate python -m pytest test/test_dc_tracker.py
"""

import os

import numpy as np
import pytest

from grs_demodulator.dc_tracker import HoldDcTracker
from grs_demodulator.grsdemodulator import GRSDemodulator

FS2_PREAMBLE = [0xAA] * 4
SYNCWORD = [0x5D, 0xE6, 0x2A, 0x7E]


def tracker_env():
    """O rastreador sob teste: o padrão, ou o do ambiente (para o A/B acima)."""
    name = os.environ.get("GRS_DEMOD_DC_TRACKER")
    return {"GRS_DEMOD_DC_TRACKER": name} if name else {}


def bits_of(data):
    return [(byte >> (7 - i)) & 1 for byte in data for i in range(8)]


def contains(haystack, needle):
    return "".join(map(str, needle)) in "".join(map(str, haystack))


def balanced_payload(rng, size=64):
    """
    Bytes aleatórios. O NGHam do FS-2 embaralha o quadro com a sequência
    CCSDS, então os bits chegam equilibrados; um payload como `00 01 ... 3F`
    (37,5% de uns) desloca a média do discriminador, e o rastreador aprende
    esse viés junto com o desvio. Ver o docstring de HoldDcTracker.
    """
    return [int(b) for b in rng.integers(0, 256, size)]


def burst(demod, payload, offset_hz):
    samples, _, _ = demod._mod.modulate(FS2_PREAMBLE + SYNCWORD + payload, L=int(demod._sps))
    n = np.arange(len(samples))
    return samples * np.exp(2j * np.pi * offset_hz * n / demod._fs)


def noise(n, rng, sigma):
    return sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def demodulate(demod, samples, window=None):
    """Em janelas do tamanho das de produção, ou de `window` amostras."""
    window = window or demod.window_bytes // 8
    samples = samples.astype(np.complex64)
    bits = []
    for start in range(0, len(samples), window):
        bits.extend(demod._process_samples(samples[start : start + window].tobytes()))
    return bits


def bursts_with_silence(demod, rng, offsets_hz, gap_s, snr_db=20.0):
    """
    Uma rajada por desvio da lista, cada uma depois de `gap_s` de ruído (mais
    uma fração de símbolo, como no ar). Ruído na banda inteira, com o SNR
    medido contra a amplitude unitária do sinal, como no grs-sdr-sim.
    """
    sigma = np.sqrt(10 ** (-snr_db / 10))
    sps = int(demod._sps)
    gap = int(gap_s * demod._fs)
    parts, payloads = [], []
    for offset in offsets_hz:
        payload = balanced_payload(rng)
        payloads.append(payload)
        parts.append(np.zeros(gap + int(rng.integers(0, sps)), dtype=complex))
        parts.append(burst(demod, payload, offset))
    parts.append(np.zeros(gap, dtype=complex))
    samples = np.concatenate(parts)
    return samples + noise(len(samples), rng, sigma), payloads


def missing(bits, payloads):
    return [k for k, payload in enumerate(payloads)
            if not contains(bits, bits_of(SYNCWORD + payload))]


@pytest.mark.parametrize("baud, offset_hz", [(1200, 300), (4800, 400)])
def test_bursts_with_tuning_error_survive_the_silence_between_them(baud, offset_hz):
    """
    O critério da task: com o preâmbulo de 4 bytes, 300 Hz a 1200 baud e
    400 Hz a 4800, o que a estação tolerava com 32 bytes. Meio segundo de
    ruído entre as rajadas, como na bancada. Com o `gate`, nenhuma rajada a
    1200 baud sai íntegra.
    """
    rng = np.random.default_rng(5)
    demod = GRSDemodulator(env={"GRS_DEMOD_BAUD": str(baud), **tracker_env()})

    samples, payloads = bursts_with_silence(demod, rng, [offset_hz] * 8, gap_s=0.5)

    assert missing(demodulate(demod, samples), payloads) == []


def test_tuning_step_costs_at_most_the_first_burst_after_it():
    """
    Ressintonia: o desvio salta de +300 para -300 Hz (1200 baud). A primeira
    rajada depois do salto pode se perder; da segunda em diante, íntegras.
    """
    rng = np.random.default_rng(8)
    demod = GRSDemodulator(env={"GRS_DEMOD_BAUD": "1200", **tracker_env()})
    offsets = [300] * 4 + [-300] * 4

    samples, payloads = bursts_with_silence(demod, rng, offsets, gap_s=0.5)
    lost = missing(demodulate(demod, samples), payloads)

    assert [k for k in lost if k != 4] == []


def tracker_and_frontend(baud=1200, fs=48000, hold_s=60.0):
    """
    O rastreador com o passa-baixa e o discriminador do demodulador, a uma
    taxa menor: os silêncios de minutos ficam baratos de simular.
    """
    demod = GRSDemodulator(env={
        "GRS_DEMOD_BAUD": str(baud), "GRS_DEMOD_SAMPLE_RATE_HZ": str(fs),
        "GRS_DEMOD_DC_HOLD_S": str(hold_s),
    })
    from scipy.signal import lfilter

    zi = [demod._zi.copy()]
    last = [np.complex64(0)]

    def frontend(x):
        y, zi[0] = lfilter(demod._taps, [1.0], x, zi=zi[0])
        prev = np.concatenate(([last[0]], y[:-1]))
        last[0] = y[-1]
        return demod._disc_gain * np.angle(y * np.conj(prev)), y

    return demod, demod._dc, frontend


def feed(tracker, frontend, x, chunk=48000):
    for start in range(0, len(x), chunk):
        frequency, iq = frontend(x[start : start + chunk])
        tracker.correct(frequency, iq)


def test_noise_does_not_erase_what_was_learned():
    """
    Uma rajada a +300 Hz, depois 30 s de ruído: a estimativa segura. O
    critério de presença é a envoltória, e o ruído não a imita.
    """
    rng = np.random.default_rng(1)
    demod, tracker, frontend = tracker_and_frontend()
    unit = demod._baudrate / 4          # Hz por unidade do discriminador
    sigma = np.sqrt(10 ** (-20 / 10))

    x = burst(demod, balanced_payload(rng, 128), 300)
    feed(tracker, frontend, x + noise(len(x), rng, sigma))
    learned = tracker.estimate
    feed(tracker, frontend, noise(30 * demod._fs, rng, sigma))

    assert learned * unit == pytest.approx(300, abs=30)
    assert tracker.estimate == pytest.approx(learned, rel=0.02)


@pytest.mark.parametrize("sigma", [0.01, 1.0, 100.0])
def test_noise_alone_is_never_taken_for_signal_at_any_level(sigma):
    """A envoltória não depende de nível: nem ruído fraco nem forte vira sinal."""
    rng = np.random.default_rng(2)
    demod, tracker, frontend = tracker_and_frontend()
    _, iq = frontend(noise(10 * demod._fs, rng, sigma))

    assert np.mean(tracker.signal_present(iq)) < 1e-3


def test_memory_expires_after_a_long_silence():
    """
    Depois do prazo sem sinal, a estimativa é descartada: a próxima passagem
    (ou outro satélite na mesma cadeia) começa do zero, e não com o desvio
    da anterior.
    """
    rng = np.random.default_rng(3)
    demod, tracker, frontend = tracker_and_frontend(hold_s=5.0)
    sigma = np.sqrt(10 ** (-20 / 10))

    x = burst(demod, balanced_payload(rng, 128), 300)
    feed(tracker, frontend, x + noise(len(x), rng, sigma))
    assert tracker.estimate != 0.0

    feed(tracker, frontend, noise(4 * demod._fs, rng, sigma))
    assert tracker.estimate != 0.0          # ainda no prazo
    feed(tracker, frontend, noise(2 * demod._fs, rng, sigma))
    assert tracker.estimate == 0.0          # passou dos 5 s


def test_first_burst_after_the_memory_expires_starts_from_scratch():
    """
    Memória errada de propósito: rajadas a +200 Hz, um silêncio maior que o
    prazo, e uma rajada a -200 Hz. Ela não pode herdar os +200 (seriam 400 Hz
    de erro): começa do zero e, pela média do preâmbulo, sai íntegra.
    """
    rng = np.random.default_rng(4)
    demod = GRSDemodulator(env={
        "GRS_DEMOD_BAUD": "1200", "GRS_DEMOD_DC_HOLD_S": "2", **tracker_env(),
    })
    sigma = np.sqrt(10 ** (-20 / 10))

    before, _ = bursts_with_silence(demod, rng, [200] * 3, gap_s=0.5)
    payload = balanced_payload(rng)
    after = np.concatenate((np.zeros(3 * demod._fs), burst(demod, payload, -200),
                            np.zeros(demod._fs // 2)))
    after = after + noise(len(after), rng, sigma)

    bits = demodulate(demod, np.concatenate((before, after)))

    assert contains(bits, bits_of(SYNCWORD + payload))


def test_window_split_does_not_change_the_output():
    """
    Mesmo IQ, em janelas de produção ou em pedaços irregulares (inclusive de
    uma amostra), com o prazo da memória vencendo no meio: bits idênticos.
    """
    rng = np.random.default_rng(6)
    env = {"GRS_DEMOD_BAUD": "4800", "GRS_DEMOD_DC_HOLD_S": "0.3"}
    reference = GRSDemodulator(env=env)
    samples, _ = bursts_with_silence(reference, rng, [400, 400, -200, 300], gap_s=0.4)
    samples = samples.astype(np.complex64)

    whole = reference._process_samples(samples.tobytes())

    chunked_demod = GRSDemodulator(env=env)
    chunked, start = [], 0
    for size in [1, 997, 24000, 3, 50000, 49, 7777, 120001] * 20:
        if start >= len(samples):
            break
        chunked.extend(chunked_demod._process_samples(samples[start : start + size].tobytes()))
        start += size

    assert chunked == whole
    assert chunked_demod._dc.estimate == reference._dc.estimate


def test_digital_silence_is_not_signal():
    """Zeros (os testes, um replay que acabou): média e variância zero, sem sinal."""
    tracker = HoldDcTracker(240000, 4800, 0.2, 60.0, 3.0)

    assert not tracker.signal_present(np.zeros(1000, dtype=np.complex64)).any()


def test_hold_is_the_default_tracker():
    assert GRSDemodulator(env={})._dc_tracker_name == "hold"
    assert isinstance(GRSDemodulator(env={})._dc, HoldDcTracker)


def test_previous_tracker_stays_selectable_without_rebuild():
    from grs_demodulator.dc_tracker import GateDcTracker

    assert isinstance(GRSDemodulator(env={"GRS_DEMOD_DC_TRACKER": "GATE"})._dc, GateDcTracker)


def test_unknown_tracker_is_refused():
    """Um nome errado no .env não pode cair calado no padrão."""
    with pytest.raises(ValueError, match="GRS_DEMOD_DC_TRACKER"):
        GRSDemodulator(env={"GRS_DEMOD_DC_TRACKER": "hodl"})


def test_non_positive_hold_is_refused():
    with pytest.raises(ValueError, match="GRS_DEMOD_DC_HOLD_S"):
        GRSDemodulator(env={"GRS_DEMOD_DC_HOLD_S": "0"})
