"""
Local CIF database manager for XRD phase matching
Handles parsing, storing, and searching local CIF files
"""

import os
import sqlite3
import json
import numpy as np
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple
from pymatgen.io.cif import CifParser
from pymatgen.core import Structure
import hashlib
from pathlib import Path
import re
import signal
import threading
import time
from utils.cif_parser import CIFParser
from utils.conditions import ambient_sql_filter


# Reference patterns are read thousands at a time during a search and again by
# matching, quantification, and the plot. Fetching one means a database round
# trip, parsing three lists of floats out of text, and re-placing every
# reflection for the working wavelength — all of it identical every time, so it
# is memoized process-wide rather than per instance: several parts of the app
# build their own LocalCIFDatabase.
_PATTERN_CACHE: "OrderedDict[tuple, Optional[Dict]]" = OrderedDict()
PATTERN_CACHE_MAX = 12000


def clear_pattern_cache() -> None:
    """Forget every cached reference pattern; call after importing or rebuilding."""
    _PATTERN_CACHE.clear()


# Connections cannot be shared between threads and matching runs on a worker,
# so each thread keeps its own read connection rather than opening one per call
_READ_CONNECTIONS = threading.local()

_DB_INSTANCES: Dict[str, "LocalCIFDatabase"] = {}

# Cu Kα band used when deciding whether a mineral already has a stored pattern.
# AMCSD DIF historically stores 1.541838; modern imports use 1.5406. Only one
# Cu reference pattern per mineral is needed — other λ are converted on read.
CU_KALPHA_WAVELENGTH = 1.5406
CU_KALPHA_WAVELENGTH_MIN = 1.5400
CU_KALPHA_WAVELENGTH_MAX = 1.5420


def get_local_database(db_path: str = None) -> "LocalCIFDatabase":
    """
    The shared LocalCIFDatabase for a path.

    Constructing one runs the schema setup and prints a banner, so building a
    fresh instance per phase — as the matching and search views used to — is
    pure overhead for an object that holds nothing but a path.
    """
    key = str(db_path) if db_path is not None else ""
    if key not in _DB_INSTANCES:
        _DB_INSTANCES[key] = LocalCIFDatabase(db_path)
    return _DB_INSTANCES[key]


def _parse_series(text) -> np.ndarray:
    """One stored pattern column as floats, JSON list or comma-separated."""
    if text is None:
        return np.array([], dtype=float)
    try:
        return np.asarray(json.loads(text), dtype=float)
    except (json.JSONDecodeError, TypeError, ValueError):
        return np.array(
            [float(x) for x in str(text).split(',') if x.strip()], dtype=float
        )


class LocalCIFDatabase:
    """Local database for CIF files with SQLite backend"""
    
    def __init__(self, db_path: str = None):
        """Initialize the local CIF database"""
        if db_path is None:
            # Create database in the same directory as the script
            script_dir = Path(__file__).parent.parent
            db_path = script_dir / "data" / "local_cif_database.db"
            
        # Create data directory if it doesn't exist
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        self.db_path = str(db_path)
        self.init_database()
    
    def init_database(self):
        """Initialize the SQLite database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create minerals table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS minerals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mineral_name TEXT NOT NULL,
                chemical_formula TEXT,
                space_group TEXT,
                crystal_system TEXT,
                cell_a REAL,
                cell_b REAL,
                cell_c REAL,
                cell_alpha REAL,
                cell_beta REAL,
                cell_gamma REAL,
                cell_volume REAL,
                density REAL,
                amcsd_id TEXT,
                authors TEXT,
                journal TEXT,
                year INTEGER,
                doi TEXT,
                cif_content TEXT NOT NULL,
                cif_hash TEXT UNIQUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create elements table for chemical search
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS mineral_elements (
                mineral_id INTEGER,
                element TEXT,
                count INTEGER,
                FOREIGN KEY (mineral_id) REFERENCES minerals (id),
                PRIMARY KEY (mineral_id, element)
            )
        ''')
        
        # Create diffraction patterns table for pre-calculated XRD data
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS diffraction_patterns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mineral_id INTEGER,
                wavelength REAL NOT NULL,
                two_theta TEXT NOT NULL,  -- JSON array of 2θ values
                intensities TEXT NOT NULL,  -- JSON array of intensity values
                d_spacings TEXT NOT NULL,  -- JSON array of d-spacing values
                max_two_theta REAL DEFAULT 90.0,
                min_d_spacing REAL DEFAULT 0.5,
                calculation_method TEXT DEFAULT 'pymatgen',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (mineral_id) REFERENCES minerals (id),
                UNIQUE (mineral_id, wavelength, max_two_theta, min_d_spacing)
            )
        ''')
        
        # Migrate: add RIR column if missing (AMCSD Reference Intensity Ratio vs corundum)
        cursor.execute("PRAGMA table_info(minerals)")
        mineral_cols = {row[1] for row in cursor.fetchall()}
        if 'rir' not in mineral_cols:
            cursor.execute('ALTER TABLE minerals ADD COLUMN rir REAL')
        # Migrate: measurement conditions, NULL meaning "not annotated" (see utils/conditions.py)
        if 'pressure_gpa' not in mineral_cols:
            cursor.execute('ALTER TABLE minerals ADD COLUMN pressure_gpa REAL')
        if 'temperature_k' not in mineral_cols:
            cursor.execute('ALTER TABLE minerals ADD COLUMN temperature_k REAL')
        
        # Create search indices
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_mineral_name ON minerals (mineral_name)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_formula ON minerals (chemical_formula)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_space_group ON minerals (space_group)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_amcsd_id ON minerals (amcsd_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_elements ON mineral_elements (element)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_diffraction_mineral ON diffraction_patterns (mineral_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_diffraction_wavelength ON diffraction_patterns (wavelength)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_conditions ON minerals (pressure_gpa, temperature_k)')
        
        conn.commit()
        conn.close()
        print(f"Local CIF database initialized at: {self.db_path}")
    
    def parse_cif_with_pymatgen(self, cif_content: str, debug=False) -> List[Dict]:
        """Parse CIF content using pymatgen library with enhanced error handling"""
        try:
            # Parse with pymatgen - try multiple approaches
            try:
                if debug:
                    print("      🔄 Trying primary pymatgen parsing...")
                parser = CifParser.from_string(cif_content)
                cif_dict = parser.as_dict()
                if debug:
                    print(f"      ✅ Primary parsing succeeded, found {len(cif_dict)} blocks")
            except Exception as e:
                if debug:
                    print(f"      ❌ Primary pymatgen parsing failed: {e}")
                # Try with more lenient parsing
                try:
                    if debug:
                        print("      🔄 Trying lenient parsing with higher occupancy tolerance...")
                    parser = CifParser.from_string(cif_content, occupancy_tolerance=10.0)
                    cif_dict = parser.as_dict()
                    if debug:
                        print(f"      ✅ Lenient parsing succeeded, found {len(cif_dict)} blocks")
                except Exception as e2:
                    if debug:
                        print(f"      ❌ Lenient parsing also failed: {e2}")
                        print("      🔄 Falling back to basic CIF parsing...")
                    return self.parse_cif_basic_fallback(cif_content, debug=debug)
            
            results = []
            for key, structure in cif_dict.items():
                try:
                    data = {}
                    
                    # Basic information
                    data['block_name'] = key
                    
                    # Get mineral name from various possible fields
                    mineral_name = (structure.get('_chemical_name_mineral') or 
                                  structure.get('_chemical_name_common') or 
                                  key or 'Unknown')
                    data['mineral_name'] = mineral_name[0] if isinstance(mineral_name, list) else mineral_name
                    
                    # Chemical formula
                    formula = (structure.get('_chemical_formula_sum') or 
                             structure.get('_chemical_formula_analytical') or 
                             structure.get('_chemical_formula_structural') or 'Unknown')
                    data['chemical_formula'] = formula[0] if isinstance(formula, list) else formula
                    
                    # Space group
                    space_group = (structure.get('_space_group_name_H-M_alt') or 
                                 structure.get('_symmetry_space_group_name_H-M') or 
                                 structure.get('_space_group_name_H-M') or 'Unknown')
                    data['space_group'] = space_group[0] if isinstance(space_group, list) else space_group
                    
                    # Crystal system
                    crystal_system = (structure.get('_symmetry_cell_setting') or 
                                    structure.get('_space_group_crystal_system') or 'Unknown')
                    data['crystal_system'] = crystal_system[0] if isinstance(crystal_system, list) else crystal_system
                    
                    # Unit cell parameters
                    try:
                        def extract_float(value):
                            if isinstance(value, list):
                                value = value[0]
                            if isinstance(value, str):
                                # Remove uncertainty in parentheses
                                value = value.split('(')[0]
                            return float(value)
                        
                        data['cell_a'] = extract_float(structure.get('_cell_length_a', 0))
                        data['cell_b'] = extract_float(structure.get('_cell_length_b', 0))
                        data['cell_c'] = extract_float(structure.get('_cell_length_c', 0))
                        data['cell_alpha'] = extract_float(structure.get('_cell_angle_alpha', 90))
                        data['cell_beta'] = extract_float(structure.get('_cell_angle_beta', 90))
                        data['cell_gamma'] = extract_float(structure.get('_cell_angle_gamma', 90))
                        
                        # Calculate volume if not provided
                        cell_volume = structure.get('_cell_volume')
                        if cell_volume:
                            data['cell_volume'] = extract_float(cell_volume)
                        else:
                            # Calculate volume from unit cell parameters
                            a, b, c = data['cell_a'], data['cell_b'], data['cell_c']
                            alpha, beta, gamma = np.radians([data['cell_alpha'], data['cell_beta'], data['cell_gamma']])
                            
                            if all(x > 0 for x in [a, b, c]):
                                volume = a * b * c * np.sqrt(1 + 2*np.cos(alpha)*np.cos(beta)*np.cos(gamma) - 
                                                           np.cos(alpha)**2 - np.cos(beta)**2 - np.cos(gamma)**2)
                                data['cell_volume'] = volume
                            else:
                                data['cell_volume'] = None
                                
                    except (ValueError, TypeError, KeyError):
                        data.update({
                            'cell_a': None, 'cell_b': None, 'cell_c': None,
                            'cell_alpha': None, 'cell_beta': None, 'cell_gamma': None,
                            'cell_volume': None
                        })
                    
                    # Physical properties
                    try:
                        density = structure.get('_exptl_crystal_density_diffrn')
                        if density:
                            if isinstance(density, list):
                                density = density[0]
                            data['density'] = float(str(density).split('(')[0])
                        else:
                            data['density'] = None
                    except (ValueError, TypeError):
                        data['density'] = None
                    
                    # Publication information
                    authors = structure.get('_publ_author_name', 'Unknown')
                    data['authors'] = authors[0] if isinstance(authors, list) else authors
                    
                    journal = structure.get('_journal_name_full', 'Unknown')
                    data['journal'] = journal[0] if isinstance(journal, list) else journal
                    
                    doi = structure.get('_journal_paper_doi')
                    data['doi'] = doi[0] if isinstance(doi, list) else doi
                    
                    # Extract year
                    try:
                        year = structure.get('_journal_year')
                        if year:
                            if isinstance(year, list):
                                year = year[0]
                            data['year'] = int(year)
                        else:
                            data['year'] = None
                    except (ValueError, TypeError):
                        data['year'] = None
                    
                    # AMCSD ID
                    amcsd_id = structure.get('_database_code_amcsd')
                    data['amcsd_id'] = amcsd_id[0] if isinstance(amcsd_id, list) else amcsd_id
                    
                    # Extract elements from formula
                    data['elements'] = self.extract_elements_from_formula(data['chemical_formula'])
                    
                    results.append(data)
                    
                except Exception as e:
                    print(f"Error parsing CIF block {key}: {e}")
                    continue
            
            return results
            
        except Exception as e:
            if debug:
                print(f"      ❌ Error parsing CIF with pymatgen: {e}")
            # Fallback to basic CIF parsing
            return self.parse_cif_basic_fallback(cif_content, debug=debug)
    
    def parse_cif_basic_fallback(self, cif_content: str, debug=False) -> List[Dict]:
        """Basic CIF parsing fallback when pymatgen fails"""
        try:
            if debug:
                print("      🔄 Attempting basic CIF parsing fallback...")
            
            results = []
            lines = cif_content.split('\n')
            current_block = None
            current_data = {}
            
            for line in lines:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                if line.startswith('data_'):
                    # Save previous block if exists
                    if current_block and current_data:
                        parsed_data = self.extract_basic_cif_data(current_data, current_block, debug=debug)
                        if parsed_data:
                            results.append(parsed_data)
                    
                    # Start new block
                    current_block = line[5:]
                    current_data = {}
                    continue
                
                # Extract key-value pairs
                if line.startswith('_') and ' ' in line:
                    parts = line.split(None, 1)
                    if len(parts) == 2:
                        key, value = parts
                        # Clean up value
                        value = value.strip("'\"")
                        current_data[key] = value
            
            # Process last block
            if current_block and current_data:
                parsed_data = self.extract_basic_cif_data(current_data, current_block, debug=debug)
                if parsed_data:
                    results.append(parsed_data)
            
            if debug:
                print(f"      📊 Basic parsing extracted {len(results)} entries")
            return results
            
        except Exception as e:
            if debug:
                print(f"      ❌ Basic CIF parsing also failed: {e}")
            return []
    
    def extract_basic_cif_data(self, cif_data: dict, block_name: str, debug=False) -> dict:
        """Extract basic data from CIF dictionary"""
        try:
            data = {}
            data['block_name'] = block_name
            
            # Extract mineral name
            data['mineral_name'] = (cif_data.get('_chemical_name_mineral') or 
                                  cif_data.get('_chemical_name_common') or 
                                  block_name or 'Unknown')
            
            # Extract formula
            data['chemical_formula'] = (cif_data.get('_chemical_formula_sum') or 
                                      cif_data.get('_chemical_formula_analytical') or 'Unknown')
            
            # Extract space group
            data['space_group'] = (cif_data.get('_space_group_name_H-M_alt') or 
                                 cif_data.get('_symmetry_space_group_name_H-M') or 'Unknown')
            
            # Extract unit cell parameters
            try:
                def safe_float(value, default=None):
                    if not value:
                        return default
                    try:
                        return float(str(value).split('(')[0])
                    except:
                        return default
                
                data['cell_a'] = safe_float(cif_data.get('_cell_length_a'))
                data['cell_b'] = safe_float(cif_data.get('_cell_length_b'))
                data['cell_c'] = safe_float(cif_data.get('_cell_length_c'))
                data['cell_alpha'] = safe_float(cif_data.get('_cell_angle_alpha'), 90.0)
                data['cell_beta'] = safe_float(cif_data.get('_cell_angle_beta'), 90.0)
                data['cell_gamma'] = safe_float(cif_data.get('_cell_angle_gamma'), 90.0)
                data['cell_volume'] = safe_float(cif_data.get('_cell_volume'))
                
            except Exception:
                data.update({
                    'cell_a': None, 'cell_b': None, 'cell_c': None,
                    'cell_alpha': None, 'cell_beta': None, 'cell_gamma': None,
                    'cell_volume': None
                })
            
            # Extract other metadata
            data['crystal_system'] = cif_data.get('_symmetry_cell_setting', 'Unknown')
            data['density'] = None
            data['authors'] = cif_data.get('_publ_author_name', 'Unknown')
            data['journal'] = cif_data.get('_journal_name_full', 'Unknown')
            data['doi'] = cif_data.get('_journal_paper_doi')
            data['amcsd_id'] = cif_data.get('_database_code_amcsd')
            
            # Extract year
            try:
                year_str = cif_data.get('_journal_year')
                data['year'] = int(year_str) if year_str else None
            except:
                data['year'] = None
            
            # Extract elements
            data['elements'] = self.extract_elements_from_formula(data['chemical_formula'])
            
            # Only return if we have essential data
            if data['mineral_name'] != 'Unknown' or data['chemical_formula'] != 'Unknown':
                return data
            
            return None
            
        except Exception as e:
            print(f"Error extracting basic CIF data: {e}")
            return None
    
    def extract_elements_from_formula(self, formula: str) -> Dict[str, int]:
        """Extract elements and their counts from chemical formula"""
        if not formula or formula == 'Unknown':
            return {}
        
        elements = {}
        try:
            # Simple regex-based extraction (could be improved)
            import re
            # Match element symbols (capital letter followed by optional lowercase)
            # followed by optional numbers
            pattern = r'([A-Z][a-z]?)(\d*\.?\d*)'
            matches = re.findall(pattern, formula)
            
            for element, count_str in matches:
                if count_str == '':
                    count = 1
                else:
                    try:
                        count = float(count_str)
                        if count.is_integer():
                            count = int(count)
                    except ValueError:
                        count = 1
                elements[element] = count
                
        except Exception as e:
            print(f"Error extracting elements from formula '{formula}': {e}")
        
        return elements
    
    def add_cif_file(self, cif_file_path: str) -> int:
        """Add a single CIF file to the database"""
        try:
            with open(cif_file_path, 'r', encoding='utf-8', errors='ignore') as f:
                cif_content = f.read()
            
            return self.add_cif_content(cif_content)
            
        except Exception as e:
            print(f"Error reading CIF file {cif_file_path}: {e}")
            return 0
    
    def add_cif_content(self, cif_content: str, debug_target_minerals=None) -> int:
        """Add CIF content to the database with enhanced debugging"""
        if debug_target_minerals is None:
            debug_target_minerals = ['epsomite', 'hexahydrite', 'magnesium', 'sulfate']
        
        # Calculate hash to avoid duplicates
        cif_hash = hashlib.md5(cif_content.encode()).hexdigest()
        
        # Check if this CIF contains target minerals (for debugging)
        content_lower = cif_content.lower()
        contains_target = any(target.lower() in content_lower for target in debug_target_minerals)
        
        if contains_target:
            print(f"\n🎯 FOUND TARGET MINERAL CIF! Hash: {cif_hash[:8]}")
            for target in debug_target_minerals:
                if target.lower() in content_lower:
                    print(f"   - Contains '{target}'")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Check if already exists
        cursor.execute('SELECT id FROM minerals WHERE cif_hash = ?', (cif_hash,))
        if cursor.fetchone():
            conn.close()
            if contains_target:
                print(f"   ❌ Already exists in database")
            return 0  # Already exists
        
        # Parse CIF content with debugging
        if contains_target:
            print(f"   🔍 Attempting to parse CIF content...")
        
        parsed_data = self.parse_cif_with_pymatgen(cif_content, debug=contains_target)
        
        if contains_target:
            print(f"   📊 Parsing result: {len(parsed_data)} structures found")
            for i, data in enumerate(parsed_data):
                print(f"      Structure {i+1}: {data.get('mineral_name', 'Unknown')} - {data.get('chemical_formula', 'Unknown')}")
        
        added_count = 0
        for data in parsed_data:
            try:
                # Debug target minerals
                mineral_name = data.get('mineral_name', 'Unknown')
                formula = data.get('chemical_formula', 'Unknown')
                
                is_target = any(target.lower() in mineral_name.lower() or 
                              target.lower() in formula.lower() 
                              for target in debug_target_minerals)
                
                if is_target:
                    print(f"\n   ✅ PROCESSING TARGET MINERAL:")
                    print(f"      Name: {mineral_name}")
                    print(f"      Formula: {formula}")
                    print(f"      Space Group: {data.get('space_group', 'Unknown')}")
                    print(f"      AMCSD ID: {data.get('amcsd_id', 'Unknown')}")
                    print(f"      Unit Cell: a={data.get('cell_a')}, b={data.get('cell_b')}, c={data.get('cell_c')}")
                
                # Insert mineral data
                cursor.execute('''
                    INSERT INTO minerals (
                        mineral_name, chemical_formula, space_group, crystal_system,
                        cell_a, cell_b, cell_c, cell_alpha, cell_beta, cell_gamma,
                        cell_volume, density, amcsd_id, authors, journal, year, doi,
                        cif_content, cif_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    data['mineral_name'], data['chemical_formula'], data['space_group'],
                    data['crystal_system'], data['cell_a'], data['cell_b'], data['cell_c'],
                    data['cell_alpha'], data['cell_beta'], data['cell_gamma'],
                    data['cell_volume'], data['density'], data['amcsd_id'],
                    data['authors'], data['journal'], data['year'], data['doi'],
                    cif_content, cif_hash
                ))
                
                mineral_id = cursor.lastrowid
                
                # Insert element data
                for element, count in data['elements'].items():
                    cursor.execute('''
                        INSERT INTO mineral_elements (mineral_id, element, count)
                        VALUES (?, ?, ?)
                    ''', (mineral_id, element, count))
                
                added_count += 1
                
                if is_target:
                    print(f"      ✅ Successfully added to database with ID: {mineral_id}")
                
            except sqlite3.IntegrityError as e:
                if contains_target:
                    print(f"      ❌ Duplicate entry for mineral {data['mineral_name']}: {e}")
                continue
            except Exception as e:
                if contains_target:
                    print(f"      ❌ Error adding mineral {data['mineral_name']}: {e}")
                continue
        
        conn.commit()
        conn.close()
        
        if contains_target:
            print(f"   📈 Final result: {added_count} minerals added from this CIF block")
        
        return added_count
    
    def conditions_coverage(self) -> Dict[str, int]:
        """Count how many rows carry parsed P/T annotations."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        clause, params = ambient_sql_filter()
        stats = {
            'total': cursor.execute('SELECT COUNT(*) FROM minerals').fetchone()[0],
            'with_pressure': cursor.execute(
                'SELECT COUNT(*) FROM minerals WHERE pressure_gpa IS NOT NULL'
            ).fetchone()[0],
            'with_temperature': cursor.execute(
                'SELECT COUNT(*) FROM minerals WHERE temperature_k IS NOT NULL'
            ).fetchone()[0],
            'ambient': cursor.execute(
                f'SELECT COUNT(*) FROM minerals WHERE {clause}', params
            ).fetchone()[0],
        }
        stats['non_ambient'] = stats['total'] - stats['ambient']
        conn.close()
        return stats

    def populate_conditions(self, progress_callback=None) -> Dict[str, int]:
        """Fill pressure_gpa/temperature_k from the CIF archive's title annotations.

        Cheap enough to re-run at will (a few seconds for the whole archive), so
        it simply rewrites every row rather than tracking what has been done.
        """
        from utils.cif_repository import get_cif_repository

        repo = get_cif_repository()
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        rows = cursor.execute(
            'SELECT id, amcsd_id FROM minerals ORDER BY id'
        ).fetchall()

        updates = []
        missing = 0
        for index, (mineral_id, amcsd_id) in enumerate(rows):
            meta = repo.get_metadata(amcsd_id) if amcsd_id else None
            if meta is None:
                missing += 1
                continue
            updates.append(
                (meta.get('pressure_gpa'), meta.get('temperature_k'), mineral_id)
            )
            if progress_callback and index % 500 == 0:
                progress_callback(index, len(rows))

        cursor.executemany(
            'UPDATE minerals SET pressure_gpa = ?, temperature_k = ? WHERE id = ?',
            updates,
        )
        conn.commit()
        conn.close()

        stats = self.conditions_coverage()
        stats['updated'] = len(updates)
        stats['no_cif'] = missing
        return stats

    def search_by_mineral_name(self, mineral_name: str, limit: int = 100,
                               ambient_only: bool = False) -> List[Dict]:
        """Search minerals by name"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        where = ['mineral_name LIKE ?']
        params: List = [f'%{mineral_name}%']
        if ambient_only:
            clause, clause_params = ambient_sql_filter()
            where.append(clause)
            params.extend(clause_params)
        params.append(limit)
        
        cursor.execute(f'''
            SELECT * FROM minerals 
            WHERE {' AND '.join(where)}
            ORDER BY mineral_name 
            LIMIT ?
        ''', params)
        
        results = []
        for row in cursor.fetchall():
            results.append(self._row_to_dict(cursor, row))
        
        conn.close()
        return results
    
    def search_by_elements(self, elements: List[str], exact_match: bool = False, limit: int = 100,
                           ambient_only: bool = False) -> List[Dict]:
        """Search minerals by chemical elements"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if ambient_only:
            ambient_clause, ambient_params = ambient_sql_filter('m')
            ambient_clause = f' AND {ambient_clause}'
        else:
            ambient_clause, ambient_params = '', []
        
        if exact_match:
            # Find minerals that contain exactly these elements
            placeholders = ','.join(['?' for _ in elements])
            cursor.execute(f'''
                SELECT m.* FROM minerals m
                WHERE m.id IN (
                    SELECT mineral_id FROM mineral_elements 
                    WHERE element IN ({placeholders})
                    GROUP BY mineral_id 
                    HAVING COUNT(DISTINCT element) = ?
                    AND mineral_id NOT IN (
                        SELECT mineral_id FROM mineral_elements 
                        WHERE element NOT IN ({placeholders})
                    )
                ){ambient_clause}
                ORDER BY m.mineral_name
                LIMIT ?
            ''', elements + [len(elements)] + elements + ambient_params + [limit])
        else:
            # Find minerals that contain any of these elements
            placeholders = ','.join(['?' for _ in elements])
            cursor.execute(f'''
                SELECT DISTINCT m.* FROM minerals m
                JOIN mineral_elements me ON m.id = me.mineral_id
                WHERE me.element IN ({placeholders}){ambient_clause}
                ORDER BY m.mineral_name
                LIMIT ?
            ''', elements + ambient_params + [limit])
        
        results = []
        for row in cursor.fetchall():
            results.append(self._row_to_dict(cursor, row))
        
        conn.close()
        return results
    
    def search_by_formula(self, formula: str, limit: int = 100,
                          ambient_only: bool = False) -> List[Dict]:
        """Search minerals by chemical formula"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        where = ['chemical_formula LIKE ?']
        params: List = [f'%{formula}%']
        if ambient_only:
            clause, clause_params = ambient_sql_filter()
            where.append(clause)
            params.extend(clause_params)
        params.append(limit)
        
        cursor.execute(f'''
            SELECT * FROM minerals 
            WHERE {' AND '.join(where)}
            ORDER BY mineral_name 
            LIMIT ?
        ''', params)
        
        results = []
        for row in cursor.fetchall():
            results.append(self._row_to_dict(cursor, row))
        
        conn.close()
        return results
    
    def get_mineral_by_id(self, mineral_id: int) -> Optional[Dict]:
        """Get mineral by database ID"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM minerals WHERE id = ?', (mineral_id,))
        row = cursor.fetchone()
        
        if row:
            result = self._row_to_dict(cursor, row)
            conn.close()
            return result
        
        conn.close()
        return None
    
    def get_mineral_by_amcsd_id(self, amcsd_id) -> Optional[Dict]:
        """
        Get mineral by AMCSD id, the identifier that survives a rebuild.

        The stored codes are zero-padded to seven characters, so a bare number
        has to be padded before it will match.
        """
        from utils.cif_repository import normalize_amcsd_id

        padded = normalize_amcsd_id(amcsd_id)
        if not padded:
            return None

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            'SELECT * FROM minerals WHERE amcsd_id = ? OR amcsd_id = ? LIMIT 1',
            (padded, padded.lstrip('0') or '0'),
        )
        row = cursor.fetchone()
        result = self._row_to_dict(cursor, row) if row else None
        conn.close()
        return result

    def bulk_import_amcsd_dif(self, dif_file_path: str, progress_callback=None) -> int:
        """
        Import entire AMCSD bulk DIF file with all minerals

        Accepts a separator-delimited bulk DIF file, a zip of one-file-per-mineral
        DIF/TXT records (as shipped by AMCSD), or a directory of those files.
        
        Args:
            dif_file_path: Path to the AMCSD bulk DIF file, zip, or directory
            progress_callback: Optional callback function for progress updates
            
        Returns:
            Number of patterns imported
        """
        try:
            print(f"\n🔨 Starting bulk AMCSD DIF import from: {dif_file_path}")
            
            mineral_blocks = self._iter_dif_blocks(dif_file_path)
            total_blocks = len(mineral_blocks)
            
            print(f"📊 Found {total_blocks} mineral blocks to process")
            
            imported_count = 0
            skipped_count = 0
            error_count = 0
            
            for i, block in enumerate(mineral_blocks):
                try:
                    # Parse this mineral block
                    dif_data = self._parse_amcsd_single_block(block)
                    
                    if dif_data and len(dif_data['two_theta']) > 0:
                        # Import this mineral
                        result = self._import_single_mineral(dif_data, dif_file_path)
                        if result == 1:
                            imported_count += 1
                        elif result == 0:
                            skipped_count += 1
                        else:
                            error_count += 1
                    else:
                        skipped_count += 1
                    
                    # Progress callback
                    if progress_callback and (i + 1) % 10 == 0:
                        progress = int((i + 1) / total_blocks * 100)
                        progress_callback(progress)
                    
                    # Status update every 100 minerals
                    if (i + 1) % 100 == 0:
                        print(f"   Progress: {i+1}/{total_blocks} blocks processed "
                              f"({imported_count} imported, {skipped_count} skipped, {error_count} errors)")
                
                except Exception as e:
                    error_count += 1
                    if i < 5:  # Print first few errors for debugging
                        print(f"   Error processing block {i+1}: {e}")
                    continue
            
            print(f"\n✅ Bulk import complete!")
            print(f"   Total blocks: {total_blocks}")
            print(f"   Imported: {imported_count}")
            print(f"   Skipped: {skipped_count}")
            print(f"   Errors: {error_count}")
            
            return imported_count
            
        except Exception as e:
            print(f"❌ Error in bulk import: {e}")
            import traceback
            traceback.print_exc()
            return 0
    
    def _split_amcsd_dif_blocks(self, content: str) -> list:
        """Split AMCSD bulk DIF file into individual mineral blocks"""
        blocks = []
        current_block = []
        
        lines = content.split('\n')
        in_block = False
        
        for line in lines:
            # Separator marks the end of a mineral block
            if '================================================================================' in line:
                if current_block:
                    blocks.append('\n'.join(current_block))
                    current_block = []
                in_block = True
            elif in_block:
                current_block.append(line)
        
        # Add last block
        if current_block:
            blocks.append('\n'.join(current_block))
        
        return blocks
    
    def _parse_amcsd_single_block(self, block: str) -> Optional[Dict]:
        """Parse a single AMCSD mineral block"""
        lines = block.split('\n')
        return self._parse_amcsd_dif_format(lines)
    
    def _import_single_mineral(self, dif_data: dict, source_file: str) -> int:
        """
        Import a single mineral's diffraction pattern
        
        Returns:
            1 = imported, 0 = skipped (already exists), -1 = error
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Check if mineral already exists
            existing = None
            if dif_data.get('amcsd_id'):
                cursor.execute('SELECT id FROM minerals WHERE amcsd_id = ?', (dif_data['amcsd_id'],))
                existing = cursor.fetchone()
            
            if not existing:
                cursor.execute('''
                    SELECT id FROM minerals 
                    WHERE mineral_name = ? AND chemical_formula = ?
                ''', (dif_data['mineral_name'], dif_data['chemical_formula']))
                existing = cursor.fetchone()
            
            if existing:
                mineral_id = existing[0]
                # Update RIR/density if newly parsed values are available
                if dif_data.get('rir') is not None or dif_data.get('density') is not None:
                    cursor.execute('''
                        UPDATE minerals
                        SET rir = COALESCE(?, rir),
                            density = COALESCE(?, density)
                        WHERE id = ?
                    ''', (dif_data.get('rir'), dif_data.get('density'), mineral_id))
            else:
                # Create new mineral entry
                cursor.execute('''
                    INSERT INTO minerals (
                        mineral_name, chemical_formula, space_group, crystal_system,
                        cell_a, cell_b, cell_c, cell_alpha, cell_beta, cell_gamma,
                        cell_volume, density, rir, amcsd_id, authors, journal, year, doi,
                        cif_content, cif_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    dif_data['mineral_name'],
                    dif_data['chemical_formula'],
                    dif_data.get('space_group', 'Unknown'),
                    dif_data.get('crystal_system', 'Unknown'),
                    dif_data.get('cell_a'),
                    dif_data.get('cell_b'),
                    dif_data.get('cell_c'),
                    dif_data.get('cell_alpha', 90.0),
                    dif_data.get('cell_beta', 90.0),
                    dif_data.get('cell_gamma', 90.0),
                    dif_data.get('cell_volume'),
                    dif_data.get('density'),
                    dif_data.get('rir'),
                    dif_data.get('amcsd_id'),
                    None, None, None, None,
                    f"# DIF imported from {os.path.basename(source_file)}",
                    hashlib.md5(f"{dif_data['mineral_name']}{dif_data.get('amcsd_id', '')}".encode()).hexdigest()
                ))
                
                mineral_id = cursor.lastrowid
                
                # Add elements
                for element, count in dif_data.get('elements', {}).items():
                    cursor.execute('''
                        INSERT INTO mineral_elements (mineral_id, element, count)
                        VALUES (?, ?, ?)
                    ''', (mineral_id, element, count))
            
            # One Cu Kα reference pattern per mineral is enough (1.5406 or
            # legacy 1.541838). Skip if any pattern in that band already exists.
            cursor.execute('''
                SELECT id FROM diffraction_patterns 
                WHERE mineral_id = ? AND wavelength BETWEEN ? AND ?
            ''', (mineral_id, CU_KALPHA_WAVELENGTH_MIN, CU_KALPHA_WAVELENGTH_MAX))
            
            if cursor.fetchone():
                conn.commit()
                conn.close()
                return 0  # Already exists (RIR may still have been updated)
            
            # Store diffraction pattern
            cursor.execute('''
                INSERT INTO diffraction_patterns 
                (mineral_id, wavelength, two_theta, intensities, d_spacings, 
                 max_two_theta, min_d_spacing, calculation_method)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                mineral_id,
                dif_data['wavelength'],
                json.dumps(dif_data['two_theta']),
                json.dumps(dif_data['intensities']),
                json.dumps(dif_data['d_spacings']),
                max(dif_data['two_theta']) if dif_data['two_theta'] else 90.0,
                min(dif_data['d_spacings']) if dif_data['d_spacings'] else 0.5,
                'DIF_import'
            ))
            
            conn.commit()
            conn.close()
            clear_pattern_cache()
            return 1  # Successfully imported
            
        except Exception as e:
            if 'conn' in locals():
                conn.close()
            return -1  # Error

    def _iter_dif_blocks(self, path: str) -> list:
        """
        Mineral blocks from a bulk DIF file, a zip archive, or a directory.

        AMCSD ships both a single separator-delimited bulk file and archives of
        one file per mineral, so accept whichever the user has on disk.
        """
        if os.path.isdir(path):
            blocks = []
            for name in sorted(os.listdir(path)):
                if not name.lower().endswith(('.dif', '.txt')):
                    continue
                with open(os.path.join(path, name), 'r', encoding='utf-8', errors='ignore') as f:
                    blocks.append(f.read())
            return blocks

        if path.lower().endswith('.zip'):
            import zipfile
            blocks = []
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    if name.endswith('/'):
                        continue
                    if not name.lower().endswith(('.dif', '.txt')):
                        continue
                    blocks.append(archive.read(name).decode('utf-8', 'ignore'))
            return blocks

        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        return self._split_amcsd_dif_blocks(content)

    def update_rir_from_dif(self, dif_file_path: str, progress_callback=None) -> Dict[str, int]:
        """
        Update RIR (and density) on existing minerals from AMCSD DIF data
        without re-importing diffraction patterns.

        Accepts a bulk DIF file, a zip archive, or a directory of DIF files.
        """
        stats = {'updated': 0, 'missing': 0, 'no_rir': 0, 'errors': 0}
        try:
            blocks = self._iter_dif_blocks(dif_file_path)
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            for i, block in enumerate(blocks):
                try:
                    dif_data = self._parse_amcsd_single_block(block)
                    if not dif_data:
                        stats['errors'] += 1
                        continue
                    if dif_data.get('rir') is None:
                        stats['no_rir'] += 1
                        continue

                    mineral_id = None
                    if dif_data.get('amcsd_id'):
                        cursor.execute('SELECT id FROM minerals WHERE amcsd_id = ?', (dif_data['amcsd_id'],))
                        row = cursor.fetchone()
                        if row:
                            mineral_id = row[0]
                    if mineral_id is None:
                        cursor.execute(
                            'SELECT id FROM minerals WHERE mineral_name = ?',
                            (dif_data['mineral_name'],)
                        )
                        row = cursor.fetchone()
                        if row:
                            mineral_id = row[0]

                    if mineral_id is None:
                        stats['missing'] += 1
                        continue

                    cursor.execute('''
                        UPDATE minerals
                        SET rir = ?, density = COALESCE(?, density)
                        WHERE id = ?
                    ''', (dif_data.get('rir'), dif_data.get('density'), mineral_id))
                    stats['updated'] += 1
                except Exception:
                    stats['errors'] += 1

                if progress_callback and (i + 1) % 50 == 0:
                    progress_callback(int((i + 1) / max(len(blocks), 1) * 100))

            conn.commit()
            conn.close()
            print(f"RIR update complete: {stats}")
            return stats
        except Exception as e:
            print(f"Error updating RIR from DIF: {e}")
            return stats
    
    def import_dif_file(self, dif_file_path: str) -> int:
        """
        Import a DIF file with diffraction pattern data into the database
        
        Args:
            dif_file_path: Path to the DIF file
            
        Returns:
            Number of patterns imported (0 or 1)
        """
        try:
            with open(dif_file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # Parse DIF file
            dif_data = self._parse_dif_file(content)
            
            if not dif_data:
                print(f"Failed to parse DIF file: {dif_file_path}")
                return 0
            
            # Check if mineral already exists
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Try to find existing mineral by AMCSD ID first (most reliable)
            existing = None
            if dif_data.get('amcsd_id'):
                cursor.execute('''
                    SELECT id FROM minerals 
                    WHERE amcsd_id = ?
                ''', (dif_data['amcsd_id'],))
                existing = cursor.fetchone()
            
            # If not found by AMCSD ID, try by name and formula
            if not existing:
                cursor.execute('''
                    SELECT id FROM minerals 
                    WHERE mineral_name = ? AND chemical_formula = ?
                ''', (dif_data['mineral_name'], dif_data['chemical_formula']))
                existing = cursor.fetchone()
            
            if existing:
                mineral_id = existing[0]
                print(f"Found existing mineral: {dif_data['mineral_name']} (ID: {mineral_id})")
                if dif_data.get('rir') is not None or dif_data.get('density') is not None:
                    cursor.execute('''
                        UPDATE minerals
                        SET rir = COALESCE(?, rir),
                            density = COALESCE(?, density)
                        WHERE id = ?
                    ''', (dif_data.get('rir'), dif_data.get('density'), mineral_id))
            else:
                # Create new mineral entry with all required fields
                cursor.execute('''
                    INSERT INTO minerals (
                        mineral_name, chemical_formula, space_group, crystal_system,
                        cell_a, cell_b, cell_c, cell_alpha, cell_beta, cell_gamma,
                        cell_volume, density, amcsd_id, authors, journal, year, doi,
                        cif_content, cif_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    dif_data['mineral_name'],
                    dif_data['chemical_formula'],
                    dif_data.get('space_group', 'Unknown'),
                    dif_data.get('crystal_system', 'Unknown'),
                    dif_data.get('cell_a'),
                    dif_data.get('cell_b'),
                    dif_data.get('cell_c'),
                    dif_data.get('cell_alpha', 90.0),
                    dif_data.get('cell_beta', 90.0),
                    dif_data.get('cell_gamma', 90.0),
                    dif_data.get('cell_volume'),
                    dif_data.get('density'),
                    dif_data.get('amcsd_id'),
                    None,  # authors
                    None,  # journal
                    None,  # year
                    None,  # doi
                    f"# DIF imported from {os.path.basename(dif_file_path)}",
                    hashlib.md5(content.encode()).hexdigest()
                ))
                
                mineral_id = cursor.lastrowid
                print(f"Created new mineral: {dif_data['mineral_name']} (ID: {mineral_id})")
                
                # Add elements
                for element, count in dif_data.get('elements', {}).items():
                    cursor.execute('''
                        INSERT INTO mineral_elements (mineral_id, element, count)
                        VALUES (?, ?, ?)
                    ''', (mineral_id, element, count))

                if dif_data.get('rir') is not None:
                    cursor.execute('UPDATE minerals SET rir = ? WHERE id = ?',
                                   (dif_data['rir'], mineral_id))
            
            # One Cu Kα reference pattern per mineral is enough
            cursor.execute('''
                SELECT id FROM diffraction_patterns 
                WHERE mineral_id = ? AND wavelength BETWEEN ? AND ?
            ''', (mineral_id, CU_KALPHA_WAVELENGTH_MIN, CU_KALPHA_WAVELENGTH_MAX))
            
            if cursor.fetchone():
                print(f"Diffraction pattern already exists for {dif_data['mineral_name']}")
                conn.commit()
                conn.close()
                return 0
            
            # Store diffraction pattern
            cursor.execute('''
                INSERT INTO diffraction_patterns 
                (mineral_id, wavelength, two_theta, intensities, d_spacings, 
                 max_two_theta, min_d_spacing, calculation_method)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                mineral_id,
                dif_data['wavelength'],
                json.dumps(dif_data['two_theta']),
                json.dumps(dif_data['intensities']),
                json.dumps(dif_data['d_spacings']),
                max(dif_data['two_theta']) if dif_data['two_theta'] else 90.0,
                min(dif_data['d_spacings']) if dif_data['d_spacings'] else 0.5,
                'DIF_import'
            ))
            
            conn.commit()
            conn.close()
            clear_pattern_cache()
            
            print(f"✅ Successfully imported DIF pattern for {dif_data['mineral_name']} ({len(dif_data['two_theta'])} peaks)")
            return 1
            
        except Exception as e:
            print(f"Error importing DIF file {dif_file_path}: {e}")
            import traceback
            traceback.print_exc()
            return 0
    
    def _parse_dif_file(self, content: str) -> Optional[Dict]:
        """
        Parse DIF file content - supports both standard DIF and AMCSD bulk format
        
        DIF format typically contains:
        - Header with mineral name, formula, wavelength
        - Data columns: 2theta, d-spacing, intensity (or d-spacing, intensity, hkl for AMCSD)
        """
        try:
            lines = content.strip().split('\n')
            
            # Check if this is AMCSD bulk format (multiple minerals)
            if '================================================================================' in content:
                print("⚠️ Detected AMCSD bulk DIF format with multiple minerals")
                print("   This format contains many minerals - use bulk import for better handling")
                print("   Attempting to parse first mineral entry...")
                return self._parse_amcsd_dif_format(lines)
            
            # Standard DIF format
            # Initialize data structure
            data = {
                'mineral_name': 'Unknown',
                'chemical_formula': 'Unknown',
                'wavelength': 1.5406,  # Default Cu Kα
                'two_theta': [],
                'intensities': [],
                'd_spacings': [],
                'elements': {}
            }
            
            # Parse header and data
            in_data_section = False
            
            for line in lines:
                line = line.strip()
                
                # Skip empty lines and comments
                if not line or line.startswith('#'):
                    continue
                
                # Parse header information
                if line.startswith('_pd_phase_name') or line.startswith('_chemical_name_mineral'):
                    data['mineral_name'] = line.split(None, 1)[1].strip().strip("'\"")
                elif line.startswith('_chemical_formula_sum'):
                    data['chemical_formula'] = line.split(None, 1)[1].strip().strip("'\"")
                    data['elements'] = self.extract_elements_from_formula(data['chemical_formula'])
                elif line.startswith('_diffrn_radiation_wavelength'):
                    try:
                        data['wavelength'] = float(line.split()[1])
                    except (ValueError, IndexError):
                        pass
                elif line.startswith('_cell_length_a'):
                    try:
                        data['cell_a'] = float(line.split()[1].split('(')[0])
                    except (ValueError, IndexError):
                        pass
                elif line.startswith('_cell_length_b'):
                    try:
                        data['cell_b'] = float(line.split()[1].split('(')[0])
                    except (ValueError, IndexError):
                        pass
                elif line.startswith('_cell_length_c'):
                    try:
                        data['cell_c'] = float(line.split()[1].split('(')[0])
                    except (ValueError, IndexError):
                        pass
                elif line.startswith('_symmetry_space_group_name_H-M'):
                    data['space_group'] = line.split(None, 1)[1].strip().strip("'\"")
                
                # Check for data section start
                elif line.startswith('loop_') or line.startswith('_pd_proc_2theta'):
                    in_data_section = True
                    continue
                
                # Parse data lines (2theta, d-spacing, intensity)
                elif in_data_section and not line.startswith('_'):
                    try:
                        parts = line.split()
                        if len(parts) >= 3:
                            two_theta = float(parts[0])
                            d_spacing = float(parts[1])
                            intensity = float(parts[2])
                            
                            data['two_theta'].append(two_theta)
                            data['d_spacings'].append(d_spacing)
                            data['intensities'].append(intensity)
                        elif len(parts) == 2:
                            # Sometimes just 2theta and intensity
                            two_theta = float(parts[0])
                            intensity = float(parts[1])
                            d_spacing = 1.5406 / (2 * np.sin(np.radians(two_theta / 2)))
                            
                            data['two_theta'].append(two_theta)
                            data['d_spacings'].append(d_spacing)
                            data['intensities'].append(intensity)
                    except (ValueError, IndexError):
                        continue
            
            # Validate that we have data
            if not data['two_theta']:
                print("No diffraction data found in DIF file")
                return None
            
            return data
            
        except Exception as e:
            print(f"Error parsing DIF file: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _parse_amcsd_dif_format(self, lines: List[str]) -> Optional[Dict]:
        """
        Parse AMCSD bulk DIF format - extracts FIRST mineral only
        Format: d-spacing, intensity, hkl indices, multiplicity
        """
        try:
            data = {
                'mineral_name': 'Unknown',
                'chemical_formula': 'Unknown',
                'wavelength': 1.5406,  # Cu Kα
                'two_theta': [],
                'intensities': [],
                'd_spacings': [],
                'elements': {},
                'amcsd_id': None
            }
            
            in_data_section = False
            data_line_count = 0
            
            for i, line in enumerate(lines):
                line = line.strip()
                
                # Stop if we've collected too many reflections (safety limit)
                if data_line_count > 10000:
                    print(f"   Reached safety limit of 10000 reflections")
                    break
                
                # Look for _END_ marker
                if '_END_' in line:
                    continue
                
                # Look for mineral name (appears after _END_)
                if not in_data_section and line and not line.startswith('_'):
                    # Check if this looks like a mineral name (capitalized, not a number)
                    if line and line[0].isupper() and not any(char.isdigit() for char in line[:5]):
                        # Skip common header/reference lines
                        skip_keywords = ['XPOW', 'Copyright', 'For reference', 'American Mineralogist', 
                                       'Locality', 'Studies', 'Journal', 'Acta', 'Zeitschrift']
                        if any(keyword in line for keyword in skip_keywords):
                            continue
                        
                        if data['mineral_name'] == 'Unknown':
                            data['mineral_name'] = line
                            print(f"   Found mineral: {line}")
                
                # Look for AMCSD ID
                if '_database_code_amcsd' in line:
                    try:
                        data['amcsd_id'] = line.split()[-1]
                        print(f"   AMCSD ID: {data['amcsd_id']}")
                    except:
                        pass
                
                # Look for cell parameters
                if 'CELL PARAMETERS:' in line:
                    try:
                        parts = line.split(':')[1].split()
                        if len(parts) >= 6:
                            data['cell_a'] = float(parts[0])
                            data['cell_b'] = float(parts[1])
                            data['cell_c'] = float(parts[2])
                            data['cell_alpha'] = float(parts[3])
                            data['cell_beta'] = float(parts[4])
                            data['cell_gamma'] = float(parts[5])
                    except:
                        pass
                
                # Look for space group
                if 'SPACE GROUP:' in line:
                    try:
                        # Extract space group after 'SPACE GROUP:'
                        space_group = line.split('SPACE GROUP:')[1].strip()
                        # Remove any trailing whitespace or comments
                        data['space_group'] = space_group.split()[0] if space_group else 'Unknown'
                        print(f"   Space Group: {data['space_group']}")
                    except:
                        pass

                # Density (g/cm3)
                if 'Density (g/cm3):' in line or 'Density (g/cm³):' in line:
                    try:
                        data['density'] = float(line.split(':')[1].strip().split()[0])
                    except (ValueError, IndexError):
                        pass

                # AMCSD RIR vs corundum (Chung method)
                if line.startswith('RIR:') or line.lstrip().startswith('RIR:'):
                    try:
                        data['rir'] = float(line.split(':')[1].strip().split()[0])
                    except (ValueError, IndexError):
                        pass
                
                # Look for data section header
                if '2-THETA' in line and 'INTENSITY' in line and 'D-SPACING' in line:
                    in_data_section = True
                    print(f"   Found data header")
                    continue
                
                # Parse diffraction data after header is found
                if in_data_section:
                    if not line.startswith('=') and not line.startswith('_') and line:
                        # Skip header and info lines
                        if 'XPOW' in line or 'Copyright' in line or 'American Mineralogist' in line:
                            continue
                        if 'Locality' in line or 'CELL PARAMETERS' in line or '2-THETA' in line:
                            continue
                        if 'H   K   L' in line or 'Multiplicity' in line:
                            continue
                            
                        try:
                            parts = line.split()
                            if len(parts) >= 3:
                                # Parse: 2-theta, intensity, d-spacing, h, k, l, multiplicity
                                two_theta = float(parts[0])
                                intensity = float(parts[1])
                                d_spacing = float(parts[2])
                                
                                data['two_theta'].append(two_theta)
                                data['intensities'].append(intensity)
                                data['d_spacings'].append(d_spacing)
                                data_line_count += 1
                                
                        except (ValueError, IndexError):
                            # Not a data line, continue
                            continue
            
            # Validate
            if not data['two_theta']:
                print("No diffraction data found in AMCSD DIF format")
                return None
            
            print(f"   ✅ Parsed {len(data['two_theta'])} reflections for {data['mineral_name']}")
            return data
            
        except Exception as e:
            print(f"Error parsing AMCSD DIF format: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def get_database_stats(self) -> Dict:
        """Get database statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM minerals')
        total_minerals = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(DISTINCT element) FROM mineral_elements')
        unique_elements = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(DISTINCT space_group) FROM minerals WHERE space_group != "Unknown"')
        unique_space_groups = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            'total_minerals': total_minerals,
            'unique_elements': unique_elements,
            'unique_space_groups': unique_space_groups,
            'database_path': self.db_path
        }
    
    def _row_to_dict(self, cursor, row) -> Dict:
        """Convert SQLite row to dictionary"""
        columns = [description[0] for description in cursor.description]
        return dict(zip(columns, row))
    
    def bulk_import_amcsd_cif(self, cif_file_path: str, progress_callback=None) -> int:
        """Import the complete AMCSD CIF file (contains multiple structures)"""
        print(f"Starting bulk import of AMCSD CIF file: {cif_file_path}")
        
        try:
            with open(cif_file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # Pre-scan for target minerals
            target_minerals = ['epsomite', 'hexahydrite', 'magnesium', 'sulfate']
            print(f"\n🔍 Pre-scanning for target minerals: {', '.join(target_minerals)}")
            
            content_lower = content.lower()
            found_targets = []
            for target in target_minerals:
                if target.lower() in content_lower:
                    count = content_lower.count(target.lower())
                    found_targets.append(f"{target} ({count} occurrences)")
            
            if found_targets:
                print(f"✅ Found target minerals in file: {', '.join(found_targets)}")
            else:
                print("❌ No target minerals found in file content")
            
            # Split the file into individual CIF blocks
            cif_blocks = self._split_cif_blocks(content)
            print(f"Found {len(cif_blocks)} CIF blocks to process")
            
            total_added = 0
            pymatgen_success = 0
            fallback_success = 0
            total_failures = 0
            
            for i, cif_block in enumerate(cif_blocks):
                try:
                    # Track which parsing method succeeded
                    initial_count = self.get_database_stats()['total_minerals']
                    added = self.add_cif_content(cif_block)
                    
                    if added > 0:
                        total_added += added
                        # Check if it was pymatgen or fallback (rough heuristic)
                        if "Attempting basic CIF parsing fallback" in cif_block:
                            fallback_success += 1
                        else:
                            pymatgen_success += 1
                    else:
                        total_failures += 1
                    
                    if progress_callback and i % 100 == 0:
                        progress = int((i / len(cif_blocks)) * 100)
                        progress_callback(progress)
                        
                        # Print progress stats
                        if i > 0:
                            success_rate = (total_added / (i + 1)) * 100
                            print(f"Progress: {i+1}/{len(cif_blocks)} blocks processed, "
                                  f"{total_added} minerals added ({success_rate:.1f}% success rate)")
                        
                except Exception as e:
                    print(f"Error processing CIF block {i}: {e}")
                    total_failures += 1
                    continue
            
            # Final statistics
            success_rate = (total_added / len(cif_blocks)) * 100
            print(f"\n=== Bulk Import Statistics ===")
            print(f"Total CIF blocks processed: {len(cif_blocks)}")
            print(f"Successfully added minerals: {total_added}")
            print(f"Failed to process: {total_failures}")
            print(f"Overall success rate: {success_rate:.1f}%")
            print(f"Pymatgen successes: {pymatgen_success}")
            print(f"Fallback parser successes: {fallback_success}")
            print(f"===============================")
            
            return total_added
            
        except Exception as e:
            print(f"Error in bulk import: {e}")
            return 0
    
    def _split_cif_blocks(self, content: str) -> List[str]:
        """Split multi-block CIF file into individual CIF blocks"""
        blocks = []
        current_block = []
        
        lines = content.split('\n')
        in_block = False
        
        for line in lines:
            line = line.strip()
            
            if line.startswith('data_'):
                # Start of new block
                if in_block and current_block:
                    # Save previous block
                    blocks.append('\n'.join(current_block))
                
                # Start new block
                current_block = [line]
                in_block = True
            elif in_block:
                current_block.append(line)
        
        # Add the last block
        if in_block and current_block:
            blocks.append('\n'.join(current_block))
        
        return blocks
    
    def calculate_and_store_diffraction_pattern(self, mineral_id: int, wavelength: float = 1.5406, 
                                              max_two_theta: float = 90.0, min_d_spacing: float = 0.5) -> bool:
        """
        Calculate and store diffraction pattern for a mineral
        
        Args:
            mineral_id: Database ID of the mineral
            wavelength: X-ray wavelength in Angstroms
            max_two_theta: Maximum 2θ angle to calculate
            min_d_spacing: Minimum d-spacing to include
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get mineral data
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT mineral_name, cif_content FROM minerals WHERE id = ?
            ''', (mineral_id,))
            
            result = cursor.fetchone()
            if not result:
                print(f"Mineral with ID {mineral_id} not found")
                conn.close()
                return False
            
            mineral_name, cif_content = result
            
            # Check if pattern already exists
            cursor.execute('''
                SELECT id FROM diffraction_patterns 
                WHERE mineral_id = ? AND wavelength = ? AND max_two_theta = ? AND min_d_spacing = ?
            ''', (mineral_id, wavelength, max_two_theta, min_d_spacing))
            
            if cursor.fetchone():
                print(f"Diffraction pattern already exists for {mineral_name} (λ={wavelength}Å)")
                conn.close()
                return True
            
            # Calculate diffraction pattern with appropriate limits for wavelength
            cif_parser = CIFParser()
            
            # Adjust limits based on wavelength to prevent excessive calculations
            if wavelength < 0.5:  # Very short wavelengths like 0.2401Å
                adjusted_max_2theta = min(max_two_theta, 30.0)  # Limit to 30° for short wavelengths
                adjusted_min_d = max(min_d_spacing, 1.0)  # Increase minimum d-spacing
            elif wavelength < 1.0:  # Short wavelengths like 0.7107Å
                adjusted_max_2theta = min(max_two_theta, 60.0)
                adjusted_min_d = max(min_d_spacing, 0.8)
            else:  # Normal wavelengths
                adjusted_max_2theta = max_two_theta
                adjusted_min_d = min_d_spacing
            
            print(f"Calculating with limits: max_2θ={adjusted_max_2theta}°, min_d={adjusted_min_d}Å")
            
            # Add timeout for calculation to prevent hanging
            start_time = time.time()
            try:
                pattern = cif_parser.calculate_xrd_pattern_from_cif(
                    cif_content, wavelength, max_2theta=adjusted_max_2theta, min_d=adjusted_min_d
                )
                calc_time = time.time() - start_time
                
                # Skip if calculation took too long or generated too many peaks
                if calc_time > 30.0:  # 30 second timeout
                    print(f"⚠️ Calculation took too long ({calc_time:.1f}s), skipping {mineral_name}")
                    conn.close()
                    return False
                
                if len(pattern.get('two_theta', [])) > 10000:  # Limit peak count
                    print(f"⚠️ Too many peaks ({len(pattern['two_theta'])}), skipping {mineral_name}")
                    conn.close()
                    return False
                    
            except Exception as calc_error:
                calc_time = time.time() - start_time
                print(f"❌ Calculation failed for {mineral_name} after {calc_time:.1f}s: {calc_error}")
                conn.close()
                return False
            
            if len(pattern.get('two_theta', [])) == 0:
                print(f"Failed to calculate diffraction pattern for {mineral_name}")
                conn.close()
                return False
            
            # Store pattern in database
            cursor.execute('''
                INSERT INTO diffraction_patterns 
                (mineral_id, wavelength, two_theta, intensities, d_spacings, 
                 max_two_theta, min_d_spacing, calculation_method)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                mineral_id,
                wavelength,
                json.dumps(pattern['two_theta'].tolist()),
                json.dumps(pattern['intensity'].tolist()),
                json.dumps(pattern['d_spacing'].tolist()),
                max_two_theta,
                min_d_spacing,
                'pymatgen'
            ))
            
            conn.commit()
            conn.close()
            clear_pattern_cache()
            
            print(f"✅ Calculated and stored diffraction pattern for {mineral_name} ({len(pattern['two_theta'])} peaks)")
            return True
            
        except Exception as e:
            print(f"❌ Error calculating diffraction pattern for mineral ID {mineral_id}: {e}")
            if 'conn' in locals():
                conn.close()
            return False
    
    def get_diffraction_pattern(self, mineral_id: int, wavelength: float = 1.5406, 
                              max_two_theta: float = 90.0, min_d_spacing: float = 0.5) -> Optional[Dict]:
        """
        Retrieve pre-calculated diffraction pattern from database and convert to target wavelength

        The stored patterns are at whatever Cu Kα the source used — AMCSD DIF
        files give 1.541838 — so a scan collected at Cu Kα1 needs every
        reflection re-placed through Bragg's law. That is real work: the
        correction runs from about 0.01° at low angle to nearly 0.09° at back
        reflection, a sizeable fraction of a typical match tolerance. It is
        also the same work for every caller asking about the same mineral, so
        the answer is memoized process-wide.

        Args:
            mineral_id: Database ID of the mineral
            wavelength: Target X-ray wavelength in Angstroms
            max_two_theta: Maximum 2θ angle (not used for retrieval, kept for compatibility)
            min_d_spacing: Minimum d-spacing (not used for retrieval, kept for compatibility)

        Returns:
            Dictionary with 'two_theta', 'intensity', 'd_spacing' arrays and unit cell parameters or None
        """
        try:
            key = (self.db_path, int(mineral_id), round(float(wavelength), 6))
        except (TypeError, ValueError):
            return None

        if key in _PATTERN_CACHE:
            _PATTERN_CACHE.move_to_end(key)
            cached = _PATTERN_CACHE[key]
            # A shallow copy: callers routinely add keys to what they get back,
            # and the arrays themselves are only ever replaced, never written into
            return dict(cached) if cached is not None else None

        pattern = self._read_diffraction_pattern(int(mineral_id), float(wavelength))
        _PATTERN_CACHE[key] = pattern
        while len(_PATTERN_CACHE) > PATTERN_CACHE_MAX:
            _PATTERN_CACHE.popitem(last=False)
        return dict(pattern) if pattern is not None else None

    def _read_connection(self) -> sqlite3.Connection:
        """
        This thread's long-lived read connection.

        Opening a connection and running the first query on it costs several
        times the query itself, which is most of the time in a bulk read of
        reference patterns. Only ever used for SELECTs, so it holds no lock
        between calls and does not block the writing paths.
        """
        pool = getattr(_READ_CONNECTIONS, 'pool', None)
        if pool is None:
            pool = _READ_CONNECTIONS.pool = {}
        if self.db_path not in pool:
            pool[self.db_path] = sqlite3.connect(self.db_path)
        return pool[self.db_path]

    def _drop_read_connection(self) -> None:
        """Discard this thread's read connection so the next read reopens."""
        pool = getattr(_READ_CONNECTIONS, 'pool', None) or {}
        conn = pool.pop(self.db_path, None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _read_diffraction_pattern(self, mineral_id: int, wavelength: float) -> Optional[Dict]:
        """One pattern straight from the database, uncached."""
        try:
            cursor = self._read_connection().cursor()

            # Prefer modern DIF_import (1.5406), then legacy AMCSD_DIF (1.541838)
            cursor.execute('''
                SELECT m.mineral_name, m.chemical_formula, m.space_group,
                       m.cell_a, m.cell_b, m.cell_c,
                       m.cell_alpha, m.cell_beta, m.cell_gamma, m.rir,
                       dp.two_theta, dp.intensities, dp.d_spacings, dp.wavelength
                FROM minerals m
                JOIN diffraction_patterns dp ON dp.mineral_id = m.id
                WHERE m.id = ? AND (dp.wavelength BETWEEN ? AND ?)
                ORDER BY 
                    CASE dp.calculation_method 
                        WHEN 'DIF_import' THEN 1
                        WHEN 'AMCSD_DIF' THEN 2
                        WHEN 'pymatgen' THEN 3
                        ELSE 4
                    END,
                    ABS(dp.wavelength - ?) ASC,
                    COALESCE(dp.max_two_theta, 90.0) DESC, 
                    COALESCE(dp.min_d_spacing, 0.5) ASC
                LIMIT 1
            ''', (mineral_id, CU_KALPHA_WAVELENGTH_MIN, CU_KALPHA_WAVELENGTH_MAX,
                  CU_KALPHA_WAVELENGTH))

            result = cursor.fetchone()

            if not result:
                return None

            (mineral_name, formula, space_group, cell_a, cell_b, cell_c,
             cell_alpha, cell_beta, cell_gamma, rir,
             two_theta_text, intensities_text, d_spacings_text,
             reference_wavelength) = result

            ref_two_theta = _parse_series(two_theta_text)
            intensities = _parse_series(intensities_text)
            d_spacings = _parse_series(d_spacings_text)

            info = {
                'mineral_name': mineral_name,
                'chemical_formula': formula,
                'space_group': space_group,
                'cell_a': cell_a,
                'cell_b': cell_b,
                'cell_c': cell_c,
                'cell_alpha': cell_alpha,
                'cell_beta': cell_beta,
                'cell_gamma': cell_gamma,
                'rir': rir,
                'reference_wavelength': reference_wavelength,
            }

            if abs(wavelength - reference_wavelength) <= 1e-6:
                info.update({
                    'two_theta': ref_two_theta,
                    'intensity': intensities,
                    'd_spacing': d_spacings,
                })
                return info

            # λ = 2d sin θ, so a new wavelength moves every line; reflections
            # it cannot reach at all are dropped from all three arrays together
            n = min(len(d_spacings), len(intensities))
            d = d_spacings[:n]
            with np.errstate(divide='ignore', invalid='ignore'):
                sin_theta = np.where(d > 0, wavelength / (2.0 * d), np.nan)
            sin_theta = np.where(sin_theta <= 1.0, sin_theta, np.nan)
            converted = 2.0 * np.degrees(np.arcsin(sin_theta))

            lo = 1.0 if wavelength < 1.0 else 5.0
            hi = 90.0 if wavelength > 1.0 else 60.0
            keep = np.isfinite(converted) & (converted >= lo) & (converted <= hi)

            info.update({
                'two_theta': converted[keep],
                'intensity': intensities[:n][keep],
                'd_spacing': d[keep],
            })
            return info

        except sqlite3.Error as e:
            # The kept-open connection may be the thing that broke; the next
            # read opens a fresh one rather than failing for the rest of the run
            self._drop_read_connection()
            print(f"Error retrieving diffraction pattern: {e}")
            return None
        except Exception as e:
            print(f"Error retrieving diffraction pattern: {e}")
            return None
    
    def bulk_calculate_diffraction_patterns(self, wavelengths: List[float] = None, 
                                          progress_callback=None) -> int:
        """
        Calculate diffraction patterns for all minerals in the database
        
        Args:
            wavelengths: List of wavelengths to calculate (default: common XRD wavelengths)
            progress_callback: Function to call with progress updates
            
        Returns:
            Number of patterns successfully calculated
        """
        if wavelengths is None:
            # Only calculate for Cu Kα - d-spacings are wavelength independent
            # We'll convert to other wavelengths using Bragg's law during matching
            wavelengths = [
                1.5406,  # Cu Kα1 - standard reference wavelength
            ]
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Get all mineral IDs and names
            cursor.execute('SELECT id, mineral_name FROM minerals ORDER BY id')
            minerals = cursor.fetchall()
            conn.close()
            
            total_calculations = len(minerals) * len(wavelengths)
            completed = 0
            successful = 0
            
            print(f"Starting bulk diffraction pattern calculation for {len(minerals)} minerals...")
            print(f"Using Cu Kα reference wavelength (λ=1.5406Å) - other wavelengths calculated on-demand using Bragg's law")
            print(f"Total calculations: {total_calculations}")
            print(f"Tip: Use 'Calculate Common Minerals Only' for much faster setup (~1000 minerals vs {len(minerals)})")
            
            for mineral_id, mineral_name in minerals:
                print(f"\nProcessing mineral: {mineral_name} (ID: {mineral_id})")
                
                for i, wavelength in enumerate(wavelengths):
                    print(f"  Wavelength {i+1}/{len(wavelengths)}: {wavelength}Å")
                    
                    try:
                        if self.calculate_and_store_diffraction_pattern(mineral_id, wavelength):
                            successful += 1
                        else:
                            print(f"  ❌ Failed for {mineral_name} at λ={wavelength}Å")
                    except KeyboardInterrupt:
                        print(f"\n⚠️ Calculation interrupted by user at mineral {mineral_name}")
                        print(f"Progress: {completed}/{total_calculations} ({completed/total_calculations*100:.1f}%) - {successful} successful")
                        return successful
                    except Exception as e:
                        print(f"  ❌ Error for {mineral_name} at λ={wavelength}Å: {e}")
                    
                    completed += 1
                    
                    if progress_callback:
                        progress = int((completed / total_calculations) * 100)
                        progress_callback(progress)
                    
                    # Progress reporting every 25 calculations for better feedback
                    if completed % 25 == 0:
                        success_rate = (successful / completed) * 100
                        print(f"\nProgress: {completed}/{total_calculations} ({completed/total_calculations*100:.1f}%) - {successful} successful ({success_rate:.1f}% success rate)")
            
            print(f"\n=== Diffraction Pattern Calculation Complete ===")
            print(f"Total calculations attempted: {total_calculations}")
            print(f"Successful calculations: {successful}")
            print(f"Success rate: {successful/total_calculations*100:.1f}%")
            print(f"===============================================")
            
            return successful
            
        except Exception as e:
            print(f"Error in bulk diffraction pattern calculation: {e}")
            return 0
    
    def get_diffraction_statistics(self) -> Dict:
        """Get statistics about stored diffraction patterns"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Total patterns
            cursor.execute('SELECT COUNT(*) FROM diffraction_patterns')
            total_patterns = cursor.fetchone()[0]
            
            # Patterns by wavelength
            cursor.execute('''
                SELECT wavelength, COUNT(*) FROM diffraction_patterns 
                GROUP BY wavelength ORDER BY wavelength
            ''')
            by_wavelength = dict(cursor.fetchall())
            
            # Minerals with patterns
            cursor.execute('SELECT COUNT(DISTINCT mineral_id) FROM diffraction_patterns')
            minerals_with_patterns = cursor.fetchone()[0]
            
            # Total minerals
            cursor.execute('SELECT COUNT(*) FROM minerals')
            total_minerals = cursor.fetchone()[0]
            
            conn.close()
            
            return {
                'total_patterns': total_patterns,
                'patterns_by_wavelength': by_wavelength,
                'minerals_with_patterns': minerals_with_patterns,
                'total_minerals': total_minerals,
                'coverage_percentage': (minerals_with_patterns / total_minerals * 100) if total_minerals > 0 else 0
            }
            
        except Exception as e:
            print(f"Error getting diffraction statistics: {e}")
            return {}
    
    def recalculate_all_diffraction_patterns(self, progress_callback=None) -> int:
        """
        Recalculate all existing diffraction patterns with improved intensity calculations
        
        Args:
            progress_callback: Function to call with progress updates
            
        Returns:
            Number of patterns successfully recalculated
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Get all existing patterns
            cursor.execute('''
                SELECT dp.id, dp.mineral_id, dp.wavelength, dp.max_two_theta, dp.min_d_spacing, 
                       m.mineral_name, m.cif_content
                FROM diffraction_patterns dp
                JOIN minerals m ON dp.mineral_id = m.id
                ORDER BY dp.mineral_id
            ''')
            
            existing_patterns = cursor.fetchall()
            conn.close()
            
            if not existing_patterns:
                print("No existing diffraction patterns found to recalculate")
                return 0
            
            print(f"🔄 Recalculating {len(existing_patterns)} diffraction patterns with improved intensity calculations...")
            print("This will replace existing patterns with more accurate intensity values.")
            
            successful = 0
            failed = 0
            
            for i, (pattern_id, mineral_id, wavelength, max_2theta, min_d, mineral_name, cif_content) in enumerate(existing_patterns):
                try:
                    print(f"\n[{i+1}/{len(existing_patterns)}] Recalculating: {mineral_name} (ID: {mineral_id})")
                    
                    # Calculate new pattern with improved method
                    cif_parser = CIFParser()
                    new_pattern = cif_parser.calculate_xrd_pattern_from_cif(
                        cif_content, wavelength, max_2theta=max_2theta, min_d=min_d
                    )
                    
                    if len(new_pattern.get('two_theta', [])) == 0:
                        print(f"  ❌ Failed to calculate new pattern for {mineral_name}")
                        failed += 1
                        continue
                    
                    # Update the existing pattern in database
                    conn = sqlite3.connect(self.db_path)
                    cursor = conn.cursor()
                    
                    cursor.execute('''
                        UPDATE diffraction_patterns 
                        SET two_theta = ?, intensities = ?, d_spacings = ?, 
                            calculation_method = 'pymatgen_improved'
                        WHERE id = ?
                    ''', (
                        json.dumps(new_pattern['two_theta'].tolist()),
                        json.dumps(new_pattern['intensity'].tolist()),
                        json.dumps(new_pattern['d_spacing'].tolist()),
                        pattern_id
                    ))
                    
                    conn.commit()
                    conn.close()
                    
                    print(f"  ✅ Updated pattern: {len(new_pattern['two_theta'])} peaks")
                    successful += 1
                    
                except Exception as e:
                    print(f"  ❌ Error recalculating pattern for {mineral_name}: {e}")
                    failed += 1
                    continue
                
                # Progress callback
                if progress_callback:
                    progress = int(((i + 1) / len(existing_patterns)) * 100)
                    progress_callback(progress)
                
                # Progress reporting every 10 patterns
                if (i + 1) % 10 == 0:
                    success_rate = (successful / (i + 1)) * 100
                    print(f"\n📊 Progress: {i+1}/{len(existing_patterns)} ({success_rate:.1f}% success rate)")
            
            print(f"\n=== Diffraction Pattern Recalculation Complete ===")
            print(f"Total patterns processed: {len(existing_patterns)}")
            print(f"Successfully recalculated: {successful}")
            print(f"Failed: {failed}")
            print(f"Success rate: {successful/len(existing_patterns)*100:.1f}%")
            print(f"================================================")
            
            return successful
            
        except Exception as e:
            print(f"Error in bulk diffraction pattern recalculation: {e}")
            return 0
    
    def validate_pattern_intensities(self, sample_size: int = 10) -> Dict:
        """
        Validate intensity calculations by comparing a sample of patterns
        
        Args:
            sample_size: Number of random patterns to validate
            
        Returns:
            Dictionary with validation statistics
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Get random sample of patterns
            cursor.execute('''
                SELECT dp.mineral_id, dp.wavelength, m.mineral_name, m.cif_content,
                       dp.two_theta, dp.intensities, dp.calculation_method
                FROM diffraction_patterns dp
                JOIN minerals m ON dp.mineral_id = m.id
                ORDER BY RANDOM()
                LIMIT ?
            ''', (sample_size,))
            
            patterns = cursor.fetchall()
            conn.close()
            
            if not patterns:
                return {'error': 'No patterns found for validation'}
            
            print(f"🔍 Validating intensity calculations for {len(patterns)} random patterns...")
            
            validation_results = {
                'total_validated': 0,
                'improved_patterns': 0,
                'similar_patterns': 0,
                'failed_validations': 0,
                'average_improvement': 0.0,
                'details': []
            }
            
            total_improvement = 0.0
            
            for mineral_id, wavelength, mineral_name, cif_content, old_2theta_json, old_intensities_json, calc_method in patterns:
                try:
                    print(f"\n📋 Validating: {mineral_name}")
                    
                    # Parse old pattern
                    old_intensities = np.array(json.loads(old_intensities_json))
                    
                    # Calculate new pattern
                    cif_parser = CIFParser()
                    new_pattern = cif_parser.calculate_xrd_pattern_from_cif(cif_content, wavelength)
                    
                    if len(new_pattern.get('intensity', [])) == 0:
                        print(f"  ❌ Failed to calculate new pattern")
                        validation_results['failed_validations'] += 1
                        continue
                    
                    new_intensities = new_pattern['intensity']
                    
                    # Compare intensity distributions
                    old_max = np.max(old_intensities) if len(old_intensities) > 0 else 1.0
                    new_max = np.max(new_intensities) if len(new_intensities) > 0 else 1.0
                    
                    # Normalize both to 100 for comparison
                    old_norm = (old_intensities / old_max) * 100 if old_max > 0 else old_intensities
                    new_norm = (new_intensities / new_max) * 100 if new_max > 0 else new_intensities
                    
                    # Calculate improvement metrics
                    intensity_range_old = np.max(old_norm) - np.min(old_norm) if len(old_norm) > 0 else 0
                    intensity_range_new = np.max(new_norm) - np.min(new_norm) if len(new_norm) > 0 else 0
                    
                    improvement = (intensity_range_new - intensity_range_old) / max(intensity_range_old, 1.0) * 100
                    total_improvement += improvement
                    
                    detail = {
                        'mineral_name': mineral_name,
                        'old_method': calc_method,
                        'old_peaks': len(old_intensities),
                        'new_peaks': len(new_intensities),
                        'intensity_improvement': improvement,
                        'old_range': intensity_range_old,
                        'new_range': intensity_range_new
                    }
                    
                    validation_results['details'].append(detail)
                    
                    if abs(improvement) > 10:  # Significant improvement
                        validation_results['improved_patterns'] += 1
                        print(f"  ✅ Significant improvement: {improvement:.1f}% better intensity range")
                    else:
                        validation_results['similar_patterns'] += 1
                        print(f"  ➖ Similar quality: {improvement:.1f}% change")
                    
                    validation_results['total_validated'] += 1
                    
                except Exception as e:
                    print(f"  ❌ Validation error: {e}")
                    validation_results['failed_validations'] += 1
                    continue
            
            if validation_results['total_validated'] > 0:
                validation_results['average_improvement'] = total_improvement / validation_results['total_validated']
            
            print(f"\n=== Intensity Validation Results ===")
            print(f"Patterns validated: {validation_results['total_validated']}")
            print(f"Significantly improved: {validation_results['improved_patterns']}")
            print(f"Similar quality: {validation_results['similar_patterns']}")
            print(f"Failed validations: {validation_results['failed_validations']}")
            print(f"Average improvement: {validation_results['average_improvement']:.1f}%")
            print(f"===================================")
            
            return validation_results
            
        except Exception as e:
            print(f"Error in pattern validation: {e}")
            return {'error': str(e)}
    
    def cleanup_non_cu_patterns(self) -> int:
        """
        Remove all diffraction patterns that are not Cu Kα (1.5406Å) wavelength
        This optimizes the database to use only the reference wavelength
        
        Returns:
            Number of patterns removed
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # First, get count of non-Cu patterns
            cu_wavelength = 1.5406
            cursor.execute('''
                SELECT COUNT(*) FROM diffraction_patterns 
                WHERE ABS(wavelength - ?) > 0.0001
            ''', (cu_wavelength,))
            
            non_cu_count = cursor.fetchone()[0]
            
            if non_cu_count == 0:
                print("✅ No non-Cu Kα patterns found. Database is already optimized.")
                conn.close()
                return 0
            
            print(f"🧹 Found {non_cu_count} non-Cu Kα patterns to remove...")
            
            # Get details of patterns to be removed
            cursor.execute('''
                SELECT wavelength, COUNT(*) as count 
                FROM diffraction_patterns 
                WHERE ABS(wavelength - ?) > 0.0001
                GROUP BY wavelength
                ORDER BY wavelength
            ''', (cu_wavelength,))
            
            wavelength_counts = cursor.fetchall()
            
            print("Patterns to be removed:")
            for wavelength, count in wavelength_counts:
                print(f"  λ = {wavelength:.4f} Å: {count} patterns")
            
            # Remove non-Cu patterns
            cursor.execute('''
                DELETE FROM diffraction_patterns 
                WHERE ABS(wavelength - ?) > 0.0001
            ''', (cu_wavelength,))
            
            removed_count = cursor.rowcount
            conn.commit()
            conn.close()
            clear_pattern_cache()
            
            print(f"✅ Successfully removed {removed_count} non-Cu Kα patterns")
            print(f"💡 Database now optimized for Cu Kα reference wavelength only")
            print(f"   Other wavelengths will be calculated on-demand using Bragg's law")
            
            return removed_count
            
        except Exception as e:
            print(f"❌ Error cleaning up non-Cu patterns: {e}")
            return 0
    
    def get_wavelength_distribution(self) -> Dict:
        """
        Get distribution of wavelengths in the diffraction patterns table
        
        Returns:
            Dictionary with wavelength statistics
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT wavelength, COUNT(*) as count 
                FROM diffraction_patterns 
                GROUP BY wavelength
                ORDER BY wavelength
            ''')
            
            wavelength_data = cursor.fetchall()
            conn.close()
            
            distribution = {}
            total_patterns = 0
            
            for wavelength, count in wavelength_data:
                distribution[wavelength] = count
                total_patterns += count
            
            return {
                'wavelength_distribution': distribution,
                'total_patterns': total_patterns,
                'unique_wavelengths': len(distribution)
            }
            
        except Exception as e:
            print(f"Error getting wavelength distribution: {e}")
            return {}

    def find_duplicate_minerals(self) -> Dict:
        """
        Find mineral rows that look like duplicates.

        Groups by normalized AMCSD id (primary) and by ``cif_hash`` (secondary).
        Same mineral name with different AMCSD ids is treated as distinct structures.
        """
        from collections import defaultdict
        from utils.cif_repository import normalize_amcsd_id

        empty = {
            "by_amcsd_id": [],
            "by_cif_hash": [],
            "extra_row_count": 0,
            "group_count": 0,
        }
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, mineral_name, chemical_formula, space_group, amcsd_id, cif_hash
                FROM minerals
                ORDER BY id
                """
            )
            rows = [dict(r) for r in cursor.fetchall()]
            conn.close()
        except Exception as e:
            print(f"Error finding duplicates: {e}")
            return empty

        by_amcsd: Dict[str, list] = defaultdict(list)
        by_hash: Dict[str, list] = defaultdict(list)
        for row in rows:
            norm = normalize_amcsd_id(row.get("amcsd_id"))
            if norm:
                by_amcsd[norm].append(row)
            cif_hash = (row.get("cif_hash") or "").strip()
            if cif_hash:
                by_hash[cif_hash].append(row)

        amcsd_groups = []
        for key, group in sorted(by_amcsd.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(group) < 2:
                continue
            amcsd_groups.append(
                {
                    "key": key,
                    "reason": "amcsd_id",
                    "count": len(group),
                    "records": group,
                    "keep_id": group[0]["id"],
                    "extra_ids": [r["id"] for r in group[1:]],
                }
            )

        # Hash groups that are not already covered by an AMCSD duplicate set
        covered_ids = {r["id"] for g in amcsd_groups for r in g["records"]}
        hash_groups = []
        for key, group in sorted(by_hash.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(group) < 2:
                continue
            if all(r["id"] in covered_ids for r in group):
                continue
            hash_groups.append(
                {
                    "key": key[:12] + "…",
                    "reason": "cif_hash",
                    "count": len(group),
                    "records": group,
                    "keep_id": group[0]["id"],
                    "extra_ids": [r["id"] for r in group[1:]],
                }
            )

        all_groups = amcsd_groups + hash_groups
        extra = sum(len(g["extra_ids"]) for g in all_groups)
        return {
            "by_amcsd_id": amcsd_groups,
            "by_cif_hash": hash_groups,
            "extra_row_count": extra,
            "group_count": len(all_groups),
        }

    def delete_minerals_by_ids(self, mineral_ids) -> int:
        """Delete minerals and their related rows. Returns number deleted."""
        ids = sorted({int(i) for i in mineral_ids if i is not None})
        if not ids:
            return 0
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        placeholders = ",".join("?" * len(ids))
        cursor.execute(
            f"DELETE FROM diffraction_patterns WHERE mineral_id IN ({placeholders})",
            ids,
        )
        cursor.execute(
            f"DELETE FROM mineral_elements WHERE mineral_id IN ({placeholders})",
            ids,
        )
        cursor.execute(
            f"DELETE FROM minerals WHERE id IN ({placeholders})",
            ids,
        )
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        clear_pattern_cache()
        return max(0, deleted)

    def dedupe_cu_kalpha_patterns(self) -> Dict[str, int]:
        """
        Keep one Cu Kα reference pattern per mineral; delete the extras.

        Prefer ``DIF_import`` near 1.5406 Å, then legacy ``AMCSD_DIF``
        (1.541838 Å). Other wavelengths outside the Cu band are left alone.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, mineral_id, wavelength, calculation_method
            FROM diffraction_patterns
            WHERE wavelength BETWEEN ? AND ?
            ORDER BY mineral_id,
                     CASE calculation_method
                         WHEN 'DIF_import' THEN 1
                         WHEN 'AMCSD_DIF' THEN 2
                         WHEN 'pymatgen' THEN 3
                         ELSE 4
                     END,
                     ABS(wavelength - ?) ASC,
                     id DESC
            """,
            (CU_KALPHA_WAVELENGTH_MIN, CU_KALPHA_WAVELENGTH_MAX, CU_KALPHA_WAVELENGTH),
        )
        rows = cursor.fetchall()
        keep_ids = set()
        delete_ids = []
        seen_minerals = set()
        for pattern_id, mineral_id, _wl, _method in rows:
            if mineral_id in seen_minerals:
                delete_ids.append(pattern_id)
            else:
                seen_minerals.add(mineral_id)
                keep_ids.add(pattern_id)

        deleted = 0
        if delete_ids:
            # Chunk deletes for SQLite variable limits
            chunk = 500
            for i in range(0, len(delete_ids), chunk):
                batch = delete_ids[i : i + chunk]
                placeholders = ",".join("?" * len(batch))
                cursor.execute(
                    f"DELETE FROM diffraction_patterns WHERE id IN ({placeholders})",
                    batch,
                )
                deleted += cursor.rowcount
            conn.commit()
        conn.close()
        clear_pattern_cache()
        return {
            "minerals_checked": len(seen_minerals),
            "patterns_kept": len(keep_ids),
            "patterns_removed": deleted,
        }
