#
#  dc_tracker.py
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
Rastreadores do desvio de frequência residual.

O erro de sintonia que sobra depois da correção de Doppler (oscilador do
satélite, TLE, o dente de serra entre dois ajustes) vira um nível DC na saída
do discriminador. Esse DC faz errar os bits isolados do syncword. O
rastreador estima o DC e o subtrai.

Dois rastreadores, escolhidos por GRS_DEMOD_DC_TRACKER:

- `hold` (padrão): segura a estimativa no silêncio entre rajadas.
- `gate`: o de antes, que esquecia o desvio a cada silêncio.

Os dois guardam estado entre janelas, e dividir o fluxo em janelas não muda
um bit da saída.
"""

import math

import numpy as np
from scipy.signal import lfilter


class GateDcTracker:
    """
    O rastreador de antes da bancada RF, mantido para comparar e voltar atrás.

    Média exponencial ponderada pelo portão do discriminador: uma amostra
    entra se |f| < `gate`, em unidades de desvio nominal. O portão deveria
    deixar o ruído de fora e não deixa: o ruído sai estreito do passa-baixa,
    e ~75% das amostras dele passam. Cada silêncio entre rajadas puxa a
    estimativa de volta para zero, e a rajada seguinte começa com ~10% do
    desvio corrigido. Com 32 bytes de preâmbulo dava tempo de reaprender
    antes do syncword; com os 4 do FS-2, não.
    """

    def __init__(self, fs, tau_s, gate):
        alpha = 1.0 - np.exp(-1.0 / (tau_s * fs))
        self._b = np.array([alpha])
        self._a = np.array([1.0, -(1.0 - alpha)])
        self._gate = gate
        self._num_zi = np.zeros(1)
        self._den_zi = np.zeros(1)

    def correct(self, frequency, iq):
        """
        :param frequency: Saída do discriminador, em unidades de desvio nominal.
        :param iq: As amostras complexas de onde ela saiu (não usadas aqui).

        :return: `frequency` sem o desvio estimado.
        """
        gate = (np.abs(frequency) < self._gate).astype(np.float64)
        weighted, self._num_zi = lfilter(self._b, self._a, frequency * gate, zi=self._num_zi)
        weight, self._den_zi = lfilter(self._b, self._a, gate, zi=self._den_zi)

        return frequency - weighted / np.maximum(weight, 1e-9)


class HoldDcTracker:
    """
    Aprende o desvio só durante as rajadas e o segura no silêncio entre elas.

    **Presença de sinal pela envoltória.** O 2GFSK tem envoltória constante;
    o ruído complexo tem envoltória de Rayleigh, com |y|^2 exponencial. A
    razão var(|y|^2) / média(|y|^2)^2, numa média exponencial de
    `ENVELOPE_TAU_SYMBOLS`, separa os dois sem depender do nível de nada:

    - sinal limpo, depois do passa-baixa: <= 0,035, mesmo com 600 Hz de
      desvio a 1200 baud (o espectro encosta na borda do filtro);
    - ruído puro: mediana ~0,8, e abaixo de 0,25 em menos de 0,1% das
      amostras.

    Com o limiar em `ENVELOPE_CV2_MAX`, o sinal é visto a partir de ~9 dB de
    SNR dentro da banda do passa-baixa (~80% das amostras; ~99% a 12 dB).
    Abaixo disso o rastreador segura o que tinha, e não aprende com ruído.

    O ruído ainda cai abaixo do limiar em ~0,1% das amostras, mas em
    corridas curtas: a maior, em 60 s de ruído, durou 2,9 símbolos. Uma
    rajada é sinal contínuo por centenas de símbolos. Por isso uma amostra
    só conta como sinal depois de `MIN_RUN_SYMBOLS` seguidos abaixo do
    limiar. Sem isso, os alarmes falsos renovavam o prazo da memória (ela
    nunca vencia no ruído), puxavam a estimativa (9% em 30 s) e, partindo do
    zero, contaminavam a média antes da primeira rajada.

    Um piso de ruído com limiar de potência não serve: no `grs-sdr-sim`
    (inclusive no Pi da bancada) o ruído é dimensionado pela potência do
    sinal em cada bloco de 8192 amostras, e o bloco em que a rajada começa
    tem menos ruído que o silêncio. O piso aprendia o valor baixo, e o ruído
    normal passava a parecer sinal. A envoltória não depende de nível. Ela
    também tira as bordas da rajada: a janela que mistura ruído e sinal tem
    variância alta.

    **Média ponderada que só anda com sinal.** soma(alfa·f) / soma(alfa),
    com constante de tempo `tau_s` contada em tempo de SINAL: no silêncio o
    numerador e o denominador ficam parados, e a rajada seguinte começa com
    a estimativa e o peso da anterior. Depois de um silêncio vazio (sem
    rajada), os dois partem do zero, e a média é a das amostras desde a
    partida, que vira exponencial depois de ~`tau_s`. Na primeira rajada,
    isso é a média do preâmbulo, que é balanceado.

    **Memória com prazo.** Depois de `hold_s` sem sinal, a estimativa é
    descartada. Uma passagem nova, ou outro satélite na mesma cadeia, não
    herda o desvio da anterior.

    O portão do discriminador (|f| < `gate`) continua, só para tirar os
    estalos do FM de uma amostra de sinal.
    """

    # Constante de tempo da média da envoltória, em símbolos. Com 1 símbolo,
    # 1,6 a 2,2% das amostras de ruído passavam por sinal; com 2, de 0 a
    # 0,08%. A rajada é reconhecida ~3 símbolos depois de começar, dentro dos
    # 32 do preâmbulo.
    ENVELOPE_TAU_SYMBOLS = 2.0

    # var(|y|^2) / média(|y|^2)^2 abaixo disto = sinal.
    ENVELOPE_CV2_MAX = 0.25

    # Símbolos seguidos abaixo do limiar antes de contar como sinal: o dobro
    # da maior corrida de ruído medida. A rajada passa a contar ~10 símbolos
    # depois de começar, e sobram ~22 do preâmbulo de 32.
    MIN_RUN_SYMBOLS = 6.0

    def __init__(self, fs, baud, tau_s, hold_s, gate):
        alpha = 1.0 - math.exp(-1.0 / (tau_s * fs))
        self._b = np.array([alpha])
        self._a = np.array([1.0, -(1.0 - alpha)])
        self._decay = 1.0 - alpha

        env_alpha = 1.0 - math.exp(-1.0 / (self.ENVELOPE_TAU_SYMBOLS * fs / baud))
        self._env_b = np.array([env_alpha])
        self._env_a = np.array([1.0, -(1.0 - env_alpha)])
        self._power_zi = np.zeros(1)
        self._power2_zi = np.zeros(1)
        self._min_run = int(round(self.MIN_RUN_SYMBOLS * fs / baud))
        # Amostras seguidas abaixo do limiar no fim da janela anterior.
        self._run = 0

        self._gate = gate
        self._hold = int(round(hold_s * fs))

        # Soma ponderada e peso, parados no silêncio.
        self._num = 0.0
        self._den = 0.0
        # Amostras desde a última que entrou na média. Começa vencido: sem
        # memória nenhuma.
        self._idle = self._hold + 1

    @property
    def estimate(self):
        """O desvio estimado agora, em unidades de desvio nominal (0 sem memória)."""
        if self._idle > self._hold or self._den <= 0.0:
            return 0.0
        return self._num / self._den

    def signal_present(self, iq):
        """
        Amostra a amostra: há sinal de envoltória constante aqui, há pelo
        menos `MIN_RUN_SYMBOLS`?

        :param iq: Amostras complexas, depois do passa-baixa.

        :return: Vetor booleano do tamanho de `iq`.
        """
        power = np.abs(iq).astype(np.float64) ** 2
        mean, self._power_zi = lfilter(self._env_b, self._env_a, power, zi=self._power_zi)
        mean2, self._power2_zi = lfilter(self._env_b, self._env_a, power * power,
                                         zi=self._power2_zi)

        # No silêncio digital (testes) a média e a variância são zero: 0 < 0
        # é falso, então ali não há sinal.
        constant = (mean2 - mean * mean) < self.ENVELOPE_CV2_MAX * mean * mean

        # Comprimento da corrida abaixo do limiar que termina em cada amostra,
        # continuando a da janela anterior.
        positions = np.arange(len(constant))
        last_break = np.where(constant, -1, positions)
        np.maximum.accumulate(last_break, out=last_break)
        run = np.where(last_break < 0, positions + 1 + self._run, positions - last_break)
        if len(run):
            self._run = min(int(run[-1]), self._min_run)

        return run >= self._min_run

    def correct(self, frequency, iq):
        """
        :param frequency: Saída do discriminador, em unidades de desvio nominal.
        :param iq: As amostras complexas de onde ela saiu, depois do passa-baixa.

        :return: `frequency` sem o desvio estimado.
        """
        n = len(frequency)
        if n == 0:
            return np.asarray(frequency, dtype=np.float64)

        used = self.signal_present(iq) & (np.abs(frequency) < self._gate)
        idx = np.flatnonzero(used)
        held = self.estimate
        positions = np.arange(n)

        estimate_at_used = np.empty(len(idx))
        if len(idx):
            # Amostras sem sinal antes de cada uma que entra. Acima do prazo,
            # a média recomeça do zero ali.
            gaps = np.diff(idx, prepend=-1 - self._idle) - 1
            restarts = set(np.flatnonzero(gaps > self._hold).tolist())
            bounds = sorted(restarts | {0, len(idx)})
            values = frequency[idx].astype(np.float64)
            num, den = self._num, self._den

            for start, stop in zip(bounds[:-1], bounds[1:]):
                if start in restarts:
                    num, den = 0.0, 0.0
                # Só as amostras com sinal, em sequência: no silêncio o filtro
                # não anda. zi = (1 - alfa) * saída anterior.
                segment = values[start:stop]
                weighted, _ = lfilter(self._b, self._a, segment, zi=[self._decay * num])
                weight, _ = lfilter(self._b, self._a, np.ones(len(segment)),
                                    zi=[self._decay * den])
                estimate_at_used[start:stop] = weighted / weight
                num, den = weighted[-1], weight[-1]

            self._num, self._den = num, den

        # Cada amostra leva a estimativa da última que entrou na média (ou a
        # que veio da janela anterior), e zero depois do prazo. Calculado
        # amostra a amostra, para não depender de onde a janela corta.
        last = np.full(n, -1, dtype=np.int64)
        last[idx] = idx
        np.maximum.accumulate(last, out=last)
        before_first = last < 0
        idle = np.where(before_first, positions + 1 + self._idle, positions - last)

        filled = np.full(n, held)
        if len(idx):
            # Posição de cada amostra em `idx`: a da última que entrou.
            order = np.searchsorted(idx, last[~before_first])
            filled[~before_first] = estimate_at_used[order]
        filled[idle > self._hold] = 0.0

        self._idle = min(int(idle[-1]), self._hold + 1)

        return frequency - filled
