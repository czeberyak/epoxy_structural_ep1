"""
src/features/stoichiometry.py

Стехиометрический калькулятор для двухкомпонентных конструкционных
эпоксидных клеев (2K EP): эпоксидная смола + аминный отвердитель
(+ инертные модификатор ударной вязкости и минеральный наполнитель).

Физическая модель
------------------
1) Стехиометрический коэффициент r ("amine-to-epoxy ratio"):

       r = [amine H] / [epoxy] = (m_hardener / AHEW) / (m_resin / EEW)

   где EEW (epoxy equivalent weight) и AHEW (amine hydrogen equivalent
   weight) - паспортные характеристики сырья, г/экв.

       r = 1.0  -> стехиометрия, максимальная теоретическая плотность
                   сшивки
       r < 1.0  -> избыток эпоксида -> непрореагировавшая смола
                   пластифицирует сетку -> снижение Tg
       r > 1.0  -> избыток амина -> непрореагировавший амин снижает
                   прочность, повышает влагопоглощение и риск коррозии
                   на алюминиевом субстрате

2) Уравнение ДиБенедетто (DiBenedetto) в форме Pascault & Williams -
   связывает Tg частично отверждённой сетки со степенью конверсии альфа:

       (Tg - Tg0) / (Tg_inf - Tg0) = lambda*alpha / (1 - (1-lambda)*alpha)

       Tg0    - Tg неотверждённой смеси мономеров
       Tg_inf - Tg сетки при alpha = 1 (теоретически полная конверсия)
       lambda - структурный параметр (~0.4-0.6 для типичных эпоксиаминных
                систем)

ИЕРАРХИЯ ИСТОЧНИКОВ ДАННЫХ (см. поля `source` у каждой константы)
-------------------------------------------------------------------
- EEW/AHEW      - открытые TDS производителей либо стандартные
                  справочные значения (расчёт по MW и числу активных H).
- Tg0, lambda   - открытая академическая литература (Pascault & Williams).
- Tg_inf для Epon 828/IPDA - прямого литературного значения именно для
  ЭТОЙ пары при подготовке модуля не найдено. Используется ОЦЕНКА,
  согласованная с (а) диапазоном достигаемого Tg 130-140 C, заявленным
  как "открытая литература" в брифе проекта, и (б) значениями Tg_inf
  структурно близких систем DGEBA + циклоалифатический/алифатический
  амин, отверждённых с Epon 828 (напр. Epikure 3223 / Epon 828:
  Tg_inf ~153 C по данным DSC/DMA - Rodriguez-Senin et al., PMC12528924).
  Это ДОПУЩЕНИЕ, а не прямая цитата - помечено явно в `tg_inf_source`,
  требует уточнения по факту DSC на реальной партии сырья.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class EpoxyResin:
    name: str
    eew_min: float  # г/экв
    eew_max: float  # г/экв
    source: str

    @property
    def eew(self) -> float:
        """Расчётное EEW - середина паспортного диапазона."""
        return (self.eew_min + self.eew_max) / 2


@dataclass(frozen=True)
class Hardener:
    name: str
    ahew: float  # г/экв
    source: str


@dataclass(frozen=True)
class DiBenedettoParams:
    """Параметры уравнения ДиБенедетто для конкретной пары смола/отвердитель."""

    tg0_c: float  # Tg неотверждённой смеси, °C
    tg_inf_c: float  # Tg при alpha=1, °C
    lam: float  # структурный параметр lambda
    tg0_source: str
    lam_source: str
    tg_inf_source: str


# --------------------------------------------------------------------------
# База данных сырьевых компонентов (открытые TDS / справочные значения)
# --------------------------------------------------------------------------

RESINS = {
    "epon828": EpoxyResin(
        name="EPON 828 (Momentive/Hexion, DGEBA)",
        eew_min=185.0,
        eew_max=192.0,
        source="TDS Momentive/Hexion EPON 828",
    ),
    "der331": EpoxyResin(
        name="D.E.R. 331 (Dow, DGEBA)",
        eew_min=182.0,
        eew_max=190.0,
        source="TDS Dow D.E.R. 331",
    ),
}

HARDENERS = {
    "jeffamine_d230": Hardener(
        name="Jeffamine D-230 (Huntsman, полиэфирамин)",
        ahew=60.0,
        source="TDS Huntsman Jeffamine D-230",
    ),
    "teta": Hardener(
        name="TETA (триэтилентетрамин)",
        ahew=24.0,
        source="справочное значение: MW=146.23 г/моль, 6 активных H "
        "(2 перв. NH2 x2H + 2 втор. NH x1H)",
    ),
    "ipda": Hardener(
        name="IPDA (изофорондиамин)",
        ahew=43.0,
        source="справочное значение: MW=170.3 г/моль, 4 активных H "
        "(2 перв. NH2 x2H)",
    ),
}

# Валидированная пара смола/отвердитель (см. README и Приоритет 1 брифа проекта)
EPON828_IPDA = DiBenedettoParams(
    tg0_c=-20.0,
    tg_inf_c=150.0,
    lam=0.58,
    tg0_source="открытая литература: Tg неотверждённого Epon 828 ~ -20 C",
    lam_source="Pascault & Williams (2002); типичный диапазон lambda "
    "0.4-0.6 для эпоксиаминных систем",
    tg_inf_source="ДОПУЩЕНИЕ (не прямая цитата): прямого литературного "
    "значения Tg_inf именно для Epon828/IPDA не найдено; оценка "
    "согласована с диапазоном достигаемого Tg 130-140 C (бриф проекта) "
    "и Tg_inf структурно близких систем DGEBA + циклоалиф./алиф. амин, "
    "отверждённых Epon 828 (напр. Epikure 3223/Epon 828: Tg_inf~153 C, "
    "DSC/DMA, PMC12528924). Требует уточнения по факту DSC на реальном "
    "сырье.",
)


# --------------------------------------------------------------------------
# Стехиометрия
# --------------------------------------------------------------------------


def stoichiometric_ratio(
    resin_mass_g: float,
    resin_eew: float,
    hardener_mass_g: float,
    hardener_ahew: float,
) -> float:
    """
    r = (m_hardener / AHEW) / (m_resin / EEW)

    r=1.0 соответствует точной стехиометрии (1 активный H амина на
    1 эпоксигруппу).
    """
    if resin_mass_g <= 0 or hardener_mass_g <= 0:
        raise ValueError("Массы компонентов должны быть положительными")
    if resin_eew <= 0 or hardener_ahew <= 0:
        raise ValueError("EEW/AHEW должны быть положительными")

    amine_h_equiv = hardener_mass_g / hardener_ahew
    epoxy_equiv = resin_mass_g / resin_eew
    return amine_h_equiv / epoxy_equiv


def hardener_mass_for_ratio(
    resin_mass_g: float,
    resin_eew: float,
    hardener_ahew: float,
    r: float = 1.0,
) -> float:
    """Масса отвердителя (г), дающая заданный коэффициент r при известной
    массе смолы."""
    if resin_mass_g <= 0 or resin_eew <= 0 or hardener_ahew <= 0 or r <= 0:
        raise ValueError("Все аргументы должны быть положительными")
    epoxy_equiv = resin_mass_g / resin_eew
    return r * epoxy_equiv * hardener_ahew


def formulation_per_100g(
    resin_eew: float,
    hardener_ahew: float,
    r: float,
    modifier_pct: float,
    filler_pct: float,
) -> dict:
    """
    Граммовки компонентов на 100 г готовой смеси.

    Модельное допущение: модификатор ударной вязкости (core-shell rubber)
    и минеральный наполнитель считаются нереакционноспособными по
    отношению к эпоксиаминной сетке - стандартное упрощение для инертных
    CSR-модификаторов и минеральных наполнителей общего назначения (не
    расходуют и не дают эквивалентов эпокси-/амино-групп).

    modifier_pct, filler_pct задаются в масс.% от 100 г ГОТОВОЙ смеси
    (не phr относительно смолы).
    """
    if not (0.0 <= modifier_pct + filler_pct < 100.0):
        raise ValueError("modifier_pct + filler_pct должны быть в [0, 100)")
    if modifier_pct < 0 or filler_pct < 0:
        raise ValueError("modifier_pct и filler_pct не могут быть отрицательными")
    if r <= 0 or resin_eew <= 0 or hardener_ahew <= 0:
        raise ValueError("r, resin_eew, hardener_ahew должны быть положительными")

    modifier_g = modifier_pct  # база расчёта - 100 г смеси
    filler_g = filler_pct
    remaining_g = 100.0 - modifier_g - filler_g  # масса (смола + отвердитель)

    # remaining = resin_g + hardener_g,  hardener_g = r*(AHEW/EEW)*resin_g
    k = r * hardener_ahew / resin_eew
    resin_g = remaining_g / (1.0 + k)
    hardener_g = remaining_g - resin_g

    r_check = stoichiometric_ratio(resin_g, resin_eew, hardener_g, hardener_ahew)

    return {
        "resin_g": round(resin_g, 3),
        "hardener_g": round(hardener_g, 3),
        "modifier_g": round(modifier_g, 3),
        "filler_g": round(filler_g, 3),
        "total_g": round(resin_g + hardener_g + modifier_g + filler_g, 3),
        "r_check": round(r_check, 4),
    }


# --------------------------------------------------------------------------
# Уравнение ДиБенедетто
# --------------------------------------------------------------------------


def dibenedetto_tg(alpha: float, params: DiBenedettoParams) -> float:
    """
    Tg частично отверждённой сетки, °C, по уравнению ДиБенедетто в форме
    Pascault & Williams:

        (Tg - Tg0) / (Tg_inf - Tg0) = lambda*alpha / (1 - (1-lambda)*alpha)

    alpha - степень конверсии, диапазон [0, 1].
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha должна быть в диапазоне [0, 1]")
    if alpha == 1.0:
        return params.tg_inf_c

    lam = params.lam
    fraction = (lam * alpha) / (1.0 - (1.0 - lam) * alpha)
    return params.tg0_c + fraction * (params.tg_inf_c - params.tg0_c)
