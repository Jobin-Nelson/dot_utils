#!/usr/bin/env python3
#
# █▀▀ █▀█ █▀▀
# █▄▄ █▄█ █▄▄
#
"""
Script to calculate boost time.
All units are in minutes
"""

import argparse
import re
import sys
import unittest
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import IntEnum, StrEnum, auto
from functools import partial
from typing import Sequence

# ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
# ┃                    Global Variables                      ┃
# ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛

# Boost per hour
BUILD_BOOST = 10
LAB_BOOST = 24
STUDY_SOUP_BOOST = 4
BUILDER_BITE_BOOST = 2

BOOST_DURATION = 60

# TIME FORMAT
TIME_FORMAT = '%a %Y-%m-%d %I:%M %p'

# Match groups for days, hours, minutes
TIMEDELTA_REGEX = re.compile(
    r'(?:(?P<days>\d+)d)?'
    r'(?:(?P<hours>\d+)h)?'
    r'(?:(?P<minutes>\d+)m)?'
)

# ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
# ┃                          Types                           ┃
# ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛


class ExitCode(IntEnum):
    PARSE_FAILED = auto()
    INCOMPATIBLE_BOOST = auto()


class UpgradeType(StrEnum):
    BUILD = auto()
    LAB = auto()


@dataclass
class Boost:
    value: int
    duration: timedelta = timedelta(minutes=BOOST_DURATION)

    def __add__(self, other: 'Boost') -> 'Boost':
        if self.value != other.value:
            bail(
                'ERROR: Cannot add boosts with different values',
                ExitCode.INCOMPATIBLE_BOOST,
            )
        return Boost(self.value, self.duration + other.duration)

    def get_boosted_time(self) -> timedelta:
        return self.duration * self.value

    def __mul__(self, x: int) -> 'Boost':
        return Boost(self.value, self.duration * x)


@dataclass
class Upgrade:
    time_left: timedelta
    boosted_time: timedelta = timedelta(0)

    def __add__(self, other: 'Upgrade') -> 'Upgrade':
        return Upgrade(
            self.time_left + other.time_left, self.boosted_time + other.boosted_time
        )

    def max_boost_time(self, boost: Boost) -> 'Upgrade':
        if self.time_left <= timedelta(0):
            return Upgrade(timedelta(0), self.boosted_time)
        # Real-world time needed to finish the remaining upgrade under continuous boost
        return Upgrade(
            timedelta(0),
            self.boosted_time + (self.time_left / boost.value),
        )

    def boosts_required(self, boost: Boost) -> int:
        if self.time_left <= timedelta(0):
            return 0
        boosted_time = boost.get_boosted_time()
        if boosted_time <= timedelta(0):
            return 0
        n, res = divmod(self.time_left, boosted_time)
        return n + (1 if res.total_seconds() > 0 else 0)

    def apply_boost(self, boost: Boost) -> 'Upgrade':
        if self.time_left <= timedelta(0) or boost.duration <= timedelta(0):
            return Upgrade(max(self.time_left, timedelta(0)), self.boosted_time)

        return (
            self.max_boost_time(boost)
            if self.is_covered_by_boost(boost)
            else Upgrade(
                self.time_left - boost.get_boosted_time(),
                self.boosted_time + boost.duration,
            )
        )

    def get_time_left(self) -> timedelta:
        return max(self.time_left + self.boosted_time, timedelta(0))

    def rem_upgrade(self, boost: Boost) -> 'Upgrade':
        return Upgrade(
            max(self.time_left - boost.get_boosted_time(), timedelta(0)),
            self.boosted_time + boost.duration,
        )

    def is_covered_by_boost(self, boost: Boost) -> bool:
        return boost.get_boosted_time() >= self.time_left


# ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
# ┃                    Utility Functions                     ┃
# ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛


def bail(message: str, code: ExitCode):
    print(message, file=sys.stderr)
    raise SystemExit(code.value)


def dt2str(t: datetime) -> str:
    return t.strftime(TIME_FORMAT)


def td2str(t: timedelta) -> str:
    days = t.days
    total_seconds = int(t.total_seconds())

    hours = (total_seconds // 3600) % 24
    minutes = (total_seconds // 60) % 60

    parts = []
    if days > 0:
        parts.append(f'{days}d')
    if hours > 0:
        parts.append(f'{hours}h')
    if minutes > 0:
        parts.append(f'{minutes}m')
    return ' '.join(parts) if parts else '0m'


def parse_timedelta(time_str: str) -> timedelta:
    cleaned = time_str.strip().lower()
    if not cleaned:
        bail('ERROR: Unable to parse time', ExitCode.PARSE_FAILED)
    parts = TIMEDELTA_REGEX.fullmatch(cleaned)
    if not parts:
        bail('ERROR: Unable to parse time', ExitCode.PARSE_FAILED)

    time_params = {k: int(v) for k, v in parts.groupdict().items() if v}
    return timedelta(**time_params)


# ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
# ┃                   Core Implementation                    ┃
# ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛


def upgrade_times(upgrade_type: UpgradeType, args: argparse.Namespace) -> None:
    match upgrade_type:
        case UpgradeType.BUILD:
            boost = Boost(BUILD_BOOST)
            rem_snack = Boost(BUILDER_BITE_BOOST, args.bite)
        case UpgradeType.LAB:
            boost = Boost(LAB_BOOST)
            rem_snack = Boost(STUDY_SOUP_BOOST, args.soup)

    now = datetime.now()

    upgrade = Upgrade(args.time_left)
    rem_boost = Boost(boost.value, args.boost)

    # Apply already-running boosts and magic snacks first
    upgrade_after_rem_boost = upgrade.apply_boost(rem_boost).apply_boost(rem_snack)
    # Apply N additional potions
    upgrade_after_n_boost = upgrade_after_rem_boost.apply_boost(boost * args.number)
    # Apply enough potions to cover the remaining upgrade completely
    upgrade_after_max_boost = upgrade_after_rem_boost.max_boost_time(boost)
    max_boosts_needed = upgrade_after_rem_boost.boosts_required(boost)

    # Headers
    print()
    print('      DATETIME          | BOOST | REM TIME')
    print('      --------          | ----- | --------')

    # Time left without additional boost
    print(
        f'{dt2str(now + upgrade_after_rem_boost.get_time_left())} |   0   | {td2str(upgrade_after_rem_boost.get_time_left())}'
    )
    # Time left with n boost
    print(
        f'{dt2str(now + upgrade_after_n_boost.get_time_left())} |  {args.number:2}   | {td2str(upgrade_after_n_boost.get_time_left())}'
    )
    # Time left with max boost
    print(
        f'{dt2str(now + upgrade_after_max_boost.get_time_left())} |  {max_boosts_needed:2}   | {td2str(upgrade_after_max_boost.get_time_left())}'
    )


# ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
# ┃                         Parser                           ┃
# ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='COC', description='Helper for calculating boost timing'
    )
    subparser = parser.add_subparsers(required=True)

    build_times = partial(upgrade_times, UpgradeType.BUILD)
    lab_times = partial(upgrade_times, UpgradeType.LAB)

    # Build parser
    build = subparser.add_parser(
        UpgradeType.BUILD.value, aliases=[UpgradeType.BUILD.value[0]]
    )
    build.add_argument(
        'time_left',
        type=parse_timedelta,
        help="Time left in dhm format",
    )
    build.add_argument(
        '-n',
        '--number',
        type=int,
        default=1,
        help='Number of boosts',
    )
    build.add_argument(
        '-b',
        '--boost',
        type=parse_timedelta,
        default=timedelta(0),
        help='builder boost left',
    )
    build.add_argument(
        '--bite',
        type=parse_timedelta,
        default=timedelta(0),
        help='builder bite boost left',
    )
    build.set_defaults(func=build_times)

    # Lab parser
    lab = subparser.add_parser(
        UpgradeType.LAB.value, aliases=[UpgradeType.LAB.value[0]]
    )
    lab.add_argument(
        'time_left',
        type=parse_timedelta,
        help="Time left in dhm format",
    )
    lab.add_argument(
        '-n',
        '--number',
        type=int,
        default=1,
        help='Number of boosts',
    )
    lab.add_argument(
        '-b',
        '--boost',
        type=parse_timedelta,
        default=timedelta(0),
        help='research boost left',
    )
    lab.add_argument(
        '-s',
        '--soup',
        type=parse_timedelta,
        default=timedelta(0),
        help='soup boost left',
    )
    lab.set_defaults(func=lab_times)

    args = parser.parse_args(argv)

    args.func(args)

    return 0


# ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
# ┃                       Unit Tests                         ┃
# ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛


class TestTimeParse(unittest.TestCase):
    def test_dhm(self):
        t = '2d3h5m'
        expected = timedelta(days=2, hours=3, minutes=5)
        self.assertEqual(expected, parse_timedelta(t))

    def test_hm_with_multiple_digits(self):
        t = '3h10m'
        expected = timedelta(hours=3, minutes=10)
        self.assertEqual(expected, parse_timedelta(t))

    def test_invalid_inputs_exit(self):
        for invalid in ['', '   ', 'invalid', '3h10x', '-5h']:
            with self.subTest(invalid=invalid):
                with self.assertRaises(SystemExit) as cm:
                    parse_timedelta(invalid)
                self.assertEqual(ExitCode.PARSE_FAILED.value, cm.exception.code)


class TestBoost(unittest.TestCase):
    def test_build_boost(self):
        # 10h upgrade covered by 1 builder potion (10x for 1h = 10h progress) -> finishes in 1h
        time_left = timedelta(hours=10)
        upgrade = Upgrade(time_left)
        boost = Boost(BUILD_BOOST)
        expected = timedelta(hours=1)

        self.assertEqual(expected, upgrade.apply_boost(boost).get_time_left())

    def test_lab_boost(self):
        # 24h upgrade covered by 1 research potion (24x for 1h = 24h progress) -> finishes in 1h
        time_left = timedelta(hours=24)
        upgrade = Upgrade(time_left)
        boost = Boost(LAB_BOOST)
        expected = timedelta(hours=1)

        self.assertEqual(expected, upgrade.apply_boost(boost).get_time_left())

    def test_build_boost_with_minutes(self):
        # 12h 23m - 10h progress = 2h 23m unboosted + 1h boosted = 3h 23m total
        time_left = timedelta(hours=12, minutes=23)
        upgrade = Upgrade(time_left)
        boost = Boost(BUILD_BOOST)
        expected = timedelta(hours=3, minutes=23)

        self.assertEqual(expected, upgrade.apply_boost(boost).get_time_left())

    def test_lab_boost_with_minutes(self):
        # 44h 23m - 24h progress = 20h 23m unboosted + 1h boosted = 21h 23m total
        time_left = timedelta(days=1, hours=20, minutes=23)
        upgrade = Upgrade(time_left)
        boost = Boost(LAB_BOOST)
        expected = timedelta(hours=21, minutes=23)

        self.assertEqual(expected, upgrade.apply_boost(boost).get_time_left())

    def test_build_boost_with_boost_left(self):
        # 15h 23m - 15h progress (1.5h at 10x) = 23m unboosted + 1h 30m boosted = 1h 53m total
        time_left = timedelta(hours=15, minutes=23)
        upgrade = Upgrade(time_left)
        boost = Boost(BUILD_BOOST) + Boost(BUILD_BOOST, timedelta(minutes=30))
        expected = timedelta(hours=1, minutes=53)

        self.assertEqual(expected, upgrade.apply_boost(boost).get_time_left())

    def test_build_boost_with_no_boost_left(self):
        # 5h upgrade fully covered by 1.5h boost (15h capacity) -> finishes in 30m real time
        time_left = timedelta(hours=5)
        upgrade = Upgrade(time_left)
        boost = Boost(BUILD_BOOST) + Boost(BUILD_BOOST, timedelta(minutes=30))
        expected = timedelta(minutes=30)

        self.assertEqual(expected, upgrade.apply_boost(boost).get_time_left())

    def test_max_boost_time_multi_boost(self):
        # 25h upgrade under continuous 10x boost takes 2h 30m real time and requires 3 potions
        time_left = timedelta(hours=25)
        upgrade = Upgrade(time_left)
        boost = Boost(BUILD_BOOST)

        self.assertEqual(
            timedelta(hours=2, minutes=30),
            upgrade.max_boost_time(boost).get_time_left(),
        )
        self.assertEqual(3, upgrade.boosts_required(boost))

    def test_max_boost_required_already_covered(self):
        # 8h upgrade with 50m of 10x boost (8h 20m capacity) needs 0 additional potions
        time_left = timedelta(hours=8)
        upgrade = Upgrade(time_left)
        active_boost = Boost(BUILD_BOOST, timedelta(minutes=50))
        after_active = upgrade.apply_boost(active_boost)

        self.assertEqual(0, after_active.boosts_required(Boost(BUILD_BOOST)))
        self.assertEqual(
            timedelta(minutes=48),
            after_active.max_boost_time(Boost(BUILD_BOOST)).get_time_left(),
        )

    def test_soup_boost_with_research_potion(self):
        # 5h lab upgrade with 1h Study Soup (4x = 4h progress) leaves 1h -> requires 1 Research Potion (24x)
        time_left = timedelta(hours=5)
        upgrade = Upgrade(time_left)
        soup = Boost(STUDY_SOUP_BOOST, timedelta(hours=1))
        lab_potion = Boost(LAB_BOOST)

        after_soup = upgrade.apply_boost(soup)
        self.assertEqual(1, after_soup.boosts_required(lab_potion))
        # 1h real time for soup + (1h / 24 = 2.5m) real time for potion = 1h 2m 30s
        self.assertEqual(
            timedelta(hours=1, minutes=2, seconds=30),
            after_soup.max_boost_time(lab_potion).get_time_left(),
        )

    def test_incompatible_boost_addition(self):
        with self.assertRaises(SystemExit) as cm:
            _ = Boost(BUILD_BOOST) + Boost(LAB_BOOST)
        self.assertEqual(ExitCode.INCOMPATIBLE_BOOST.value, cm.exception.code)


if __name__ == '__main__':
    raise SystemExit(main())
