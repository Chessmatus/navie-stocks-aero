"""Synthetic local RHS observations. A case is a complete experiment, not one row."""
from dataclasses import dataclass
import numpy as np

TERMS = ("q", "r", "s", "q_x", "q_xx", "q_yy", "r_xx", "r_yy", "r_x",
         "s_x", "s_y", "r q_x", "q r_x", "s q_y", "q s_y", "r_y", "s r_y")
LATEX = (r"q", r"r", r"s", r"q_x", r"q_{xx}", r"q_{yy}", r"r_{xx}", r"r_{yy}",
         r"r_x", r"s_x", r"s_y", r"r q_x", r"q r_x", r"s q_y", r"q s_y", r"r_y", r"s r_y")
# All equations use nondimensional variables. A positive case multiplier varies the RHS.
FAMILIES = [
    ("1", "Гидродинамика", "q — скорость сдвига, r — давление", {"q_yy": .35, "r_x": -.8}),
    ("2", "Аэродинамика", "q — возмущение скорости в потоке, r — давление", {"q_x": -.7, "q_yy": .25, "r_x": -.8}),
    ("3", "Рассеяние ЭМ-волны", "q — электрическое поле, r — магнитное, s — ток источника", {"r_x": -.9, "q": -.4, "s": -.6}),
    ("4", "СВЧ-линия", "q — напряжение, r — ток линии", {"r_x": -.85, "q": -.32}),
    ("5", "Масса и пружина", "q — скорость, r — смещение, s — внешняя сила", {"q": -.45, "r": -1.2, "s": .75}),
    ("6", "RLC-контур", "q — ток, r — заряд, s — напряжение источника", {"q": -.55, "r": -.9, "s": .65}),
    ("7", "Упругость", "q — скорость частицы, r — нормальное напряжение", {"r_x": .9}),
    ("8", "Продольная волна", "q — скорость частицы, r — смещение", {"r_xx": .85}),
    ("9а", "Мембрана", "q — поперечная скорость, r — отклонение мембраны", {"r_xx": .65, "r_yy": .65, "q": -.3}),
    ("9б", "Теплопроводность", "q — температура", {"q_xx": .45, "q_yy": .45}),
    ("10", "Акустика лабиринта", "q — давление, r и s — компоненты скорости", {"r_x": -.85, "s_y": -.85}),
    ("11", "Уравнения Эйлера", "q — плотность, r и s — компоненты скорости", {"r q_x": -1., "q r_x": -1., "s q_y": -1., "q s_y": -1.}),
    ("12", "Магнитная гидродинамика", "q — поперечное магнитное поле, r и s — продольная и поперечная скорости", {"r q_x": -1., "q r_x": -1., "s_x": .6}),
    ("13", "Вязкоупругая жидкость", "q — касательное напряжение, r — продольная скорость, s — поперечное нормальное полимерное напряжение", {"q": -.75, "r_y": .8, "s r_y": 1.}),
    ("14", "Линеаризованная гравитация", "q — скорость изменения компоненты метрического возмущения, r — возмущение, s — источник", {"r_xx": .8, "s": .4}),
]
WIDTH = 32


@dataclass
class Case:
    family: int
    seed: int
    truth: np.ndarray
    fit: tuple
    guard: tuple
    test: tuple


def design(rng, profiles, changed):
    """Analytic jets of independent Fourier fields on periodic horizontal sections."""
    k = rng.integers(1, 5, (profiles, 3, 1, 8))
    l = rng.integers(-4, 5, k.shape)
    phase = rng.uniform(0, 2*np.pi, k.shape)
    x = 2*np.pi*np.arange(WIDTH)[None, None, :, None]/WIDTH
    y = rng.uniform(0, 2*np.pi, (profiles, 1, 1, 1))
    amp = rng.normal(0, .35, k.shape)
    if changed:
        amp *= np.array([1.5, .7, 1.25])[None, :, None, None]
    angle = k*x + l*y + phase
    sine, cosine = amp*np.sin(angle), amp*np.cos(angle)
    def channels(values):
        return values.sum(axis=-1).transpose(1, 0, 2).reshape(3, -1)
    q, r, s = channels(sine)
    # A positive offset also allows q to represent density.
    q = q + 4
    qx, rx, sx = channels(k*cosine)
    qy, ry, sy = channels(l*cosine)
    qxx, rxx, _ = channels(-k*k*sine)
    qyy, ryy, _ = channels(-l*l*sine)
    return np.column_stack((q, r, s, qx, qxx, qyy, rxx, ryy, rx, sx, sy,
                            r*qx, q*rx, s*qy, q*sy, ry, s*ry))


def make_case(family, seed):
    rng = np.random.default_rng(seed)
    spec = FAMILIES[family][3]
    truth = np.array([spec.get(term, 0.) for term in TERMS])*rng.uniform(.75, 1.25)
    def observe(count, changed):
        x = design(rng, count, changed)
        clean = x @ truth
        noise = rng.normal(size=(count, WIDTH))
        noise = (noise + .5*np.roll(noise, 1, axis=1))/np.sqrt(1.25)
        y = clean + .06*np.sqrt(np.mean(clean**2))*noise.ravel()
        return x, y
    return Case(family, seed, truth, observe(10, False), observe(6, True), observe(6, True))


def collection(split, per_family):
    return [make_case(f, split*100000 + f*100 + i)
            for f in range(len(FAMILIES)) for i in range(per_family)]
