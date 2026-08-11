#!/usr/bin/env python3
"""
Fill minerals.chemical_formula (and mineral_elements) from the IMA export.

AMCSD DIF imports leave chemical_formula NULL. Official IMA chemistry covers
named minerals; remaining AMCSD entries often store a composition string as
the mineral name, which we reuse as the formula when it looks chemical.
"""

import os
import re
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.ima_mineral_database import get_ima_database


DB_PATH = os.path.join('data', 'local_cif_database.db')

# Simple binaries / oxides stored as the AMCSD "name", e.g. AgBr, SiO2, AlN
_SIMPLE_FORMULA = re.compile(
    r'^[A-Z][a-z]?(?:\s?[A-Z][a-z]?\d*\.?\d*)+$'
)
_HAS_DIGIT = re.compile(r'\d')
_ELEMENT_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*\.?\d*)')

_KNOWN_ELEMENTS = {
    'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca',
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr',
    'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
    'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
    'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
    'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th',
    'Pa', 'U', 'Np', 'Pu',
}


def looks_like_formula(name: str) -> bool:
    """True when an unmatched mineral_name is probably a composition string."""
    if not name or len(name) < 2:
        return False
    compact = name.replace(' ', '')
    if _SIMPLE_FORMULA.match(compact):
        return True
    if _HAS_DIGIT.search(name) and ('(' in name or '*' in name or '·' in name):
        return True
    if _HAS_DIGIT.search(name) and re.search(r'[A-Z][a-z]?\d', name):
        return True
    return False


def elements_from_formula(formula: str):
    """Best-effort element symbols from a formula string."""
    if not formula:
        return []
    seen = []
    for element, _count in _ELEMENT_TOKEN.findall(formula):
        if element in _KNOWN_ELEMENTS and element not in seen:
            seen.append(element)
    return seen


def update_formulas(commit: bool = True):
    print("=" * 70)
    print("Update mineral formulas from IMA database")
    print("=" * 70)

    ima = get_ima_database()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute('SELECT id, mineral_name, chemical_formula FROM minerals')
    minerals = cursor.fetchall()
    print(f"Minerals to check: {len(minerals)}")

    from_ima = 0
    from_name = 0
    already = 0
    skipped = 0
    elements_rows = 0

    cursor.execute('DELETE FROM mineral_elements')

    for i, (mineral_id, mineral_name, existing) in enumerate(minerals):
        formula = None
        element_symbols = []

        info = ima.get_mineral_info(mineral_name) if mineral_name else None
        if info:
            formula = (info.get('chemistry') or '').strip() or None
            element_symbols = [
                e for e in (info.get('elements') or '').split()
                if e in _KNOWN_ELEMENTS
            ]
            if formula:
                from_ima += 1
        elif looks_like_formula(mineral_name):
            formula = mineral_name.strip()
            from_name += 1
            element_symbols = elements_from_formula(formula)
        elif existing and existing not in ('Unknown',):
            formula = existing
            already += 1
            element_symbols = elements_from_formula(formula)
        else:
            skipped += 1

        if formula:
            cursor.execute(
                'UPDATE minerals SET chemical_formula = ? WHERE id = ?',
                (formula, mineral_id),
            )
            for element in element_symbols:
                cursor.execute(
                    'INSERT OR IGNORE INTO mineral_elements '
                    '(mineral_id, element, count) VALUES (?, ?, ?)',
                    (mineral_id, element, 1),
                )
                elements_rows += 1

        if (i + 1) % 2000 == 0:
            print(f"  Progress: {i + 1}/{len(minerals)}")

    print("\nSummary")
    print(f"  From IMA chemistry:     {from_ima}")
    print(f"  From formula-like name: {from_name}")
    print(f"  Kept existing formula:  {already}")
    print(f"  Still empty:            {skipped}")
    print(f"  Element index rows:     {elements_rows}")

    if commit:
        conn.commit()
        print("\n✅ Committed formula updates to database")
    else:
        conn.rollback()
        print("\n(dry run — rolled back)")

    cursor.execute(
        "SELECT COUNT(*) FROM minerals "
        "WHERE chemical_formula IS NOT NULL AND chemical_formula != ''"
    )
    print(f"Minerals with formula now: {cursor.fetchone()[0]} / {len(minerals)}")

    cursor.execute(
        "SELECT mineral_name, chemical_formula FROM minerals "
        "WHERE chemical_formula IS NOT NULL AND chemical_formula != '' "
        "ORDER BY mineral_name LIMIT 12"
    )
    print("\nSample:")
    for name, formula in cursor.fetchall():
        print(f"  {name}: {formula}")

    conn.close()


if __name__ == '__main__':
    update_formulas(commit=True)
