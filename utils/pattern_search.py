"""
Pattern-based search functionality for XRD phase identification
Implements both peak-based and correlation-based matching algorithms
"""

import numpy as np
import sqlite3
import json
from typing import Dict, List, Tuple, Optional
from scipy import signal
from scipy.stats import pearsonr
from scipy.interpolate import interp1d
from utils.local_database import LocalCIFDatabase
from utils.ima_mineral_database import get_ima_database
from utils.conditions import ambient_sql_filter
import time


# Reference patterns are stored at whatever Cu Kα the source used: AMCSD DIF
# files give 1.541838, other calculators give 1.5406. Asking for one exact
# value silently selects nothing, so accept the whole Cu Kα window and convert
# from the wavelength each row was actually calculated at.
CU_KALPHA_MIN = 1.5400
CU_KALPHA_MAX = 1.5420

def parse_series(text) -> np.ndarray:
    """
    One stored pattern column as floats.

    Older rows hold a JSON list and the AMCSD import writes a comma-separated
    string, sometimes with a trailing separator, so both have to be accepted.
    """
    if text is None:
        return np.array([], dtype=float)
    if isinstance(text, (list, tuple, np.ndarray)):
        return np.asarray(text, dtype=float)
    try:
        return np.asarray(json.loads(text), dtype=float)
    except (json.JSONDecodeError, TypeError, ValueError):
        return np.array(
            [float(x) for x in str(text).split(',') if x.strip()], dtype=float
        )


REFERENCE_PATTERN_SQL = '''
    SELECT m.id, m.mineral_name, m.chemical_formula, m.space_group,
           m.cell_a, m.cell_b, m.cell_c, m.cell_alpha, m.cell_beta, m.cell_gamma,
           dp.two_theta, dp.intensities, dp.d_spacings, dp.wavelength
    FROM minerals m
    JOIN diffraction_patterns dp ON m.id = dp.mineral_id
    WHERE dp.wavelength BETWEEN ? AND ?
    {ambient_clause}
    ORDER BY m.id,
             CASE dp.calculation_method
                 WHEN 'AMCSD_DIF' THEN 1
                 WHEN 'pymatgen' THEN 2
                 ELSE 3
             END
'''


class PatternSearchEngine:
    """
    Advanced pattern search engine for XRD phase identification
    Supports both peak-based and correlation-based matching
    """
    
    def __init__(self, db_path: str = None):
        """Initialize the pattern search engine"""
        self.local_db = LocalCIFDatabase(db_path)
        self.ima_db = get_ima_database()

    def _iter_reference_patterns(self, cursor, ambient_only: bool,
                                 candidate_ids: Optional[List[int]] = None):
        """
        One Cu Kα reference pattern per mineral, best calculation method first.

        Yields the raw rows of REFERENCE_PATTERN_SQL, skipping a mineral once
        it has been seen so a database holding several Cu Kα patterns for the
        same phase cannot enter it into the results twice.

        When `candidate_ids` is set, only those minerals are loaded — used after
        an index screen so Peak Match scores a pool instead of the whole DB.
        """
        ambient_clause, ambient_params = '', []
        if ambient_only:
            clause, ambient_params = ambient_sql_filter('m')
            ambient_clause = f'AND {clause}'

        params: list = [CU_KALPHA_MIN, CU_KALPHA_MAX]
        id_clause = ''
        if candidate_ids is not None:
            ids = [int(i) for i in candidate_ids]
            if not ids:
                return
            placeholders = ','.join('?' * len(ids))
            id_clause = f'AND m.id IN ({placeholders})'
            params.extend(ids)
        params.extend(ambient_params)

        extra = ' '.join(part for part in (ambient_clause, id_clause) if part)
        cursor.execute(
            REFERENCE_PATTERN_SQL.format(ambient_clause=extra),
            params,
        )

        seen = set()
        for row in cursor.fetchall():
            if row[0] in seen:
                continue
            seen.add(row[0])
            yield row

    def _at_wavelength(self, two_theta: np.ndarray, intensity: np.ndarray,
                       d_spacings: np.ndarray, ref_wavelength: float,
                       exp_wavelength: float):
        """
        Reference lines placed where the measured wavelength puts them.

        Reflections Bragg's law cannot reach at the new wavelength are dropped
        from the positions and the intensities together, so the two arrays stay
        the same length and keep pointing at the same lines.
        """
        try:
            ref_wavelength = float(ref_wavelength)
        except (TypeError, ValueError):
            ref_wavelength = CU_KALPHA_MIN
        if abs(float(exp_wavelength) - ref_wavelength) <= 0.0001:
            return two_theta, intensity

        n = min(len(d_spacings), len(intensity))
        converted = self._convert_wavelength(d_spacings[:n], exp_wavelength)
        keep = np.isfinite(converted)
        return converted[keep], np.asarray(intensity[:n])[keep]

    @staticmethod
    def _enrich_ima(result: Dict, ima_db) -> Dict:
        """Attach IMA chemistry/space group after ranking, not during the walk."""
        name = result.get('mineral_name')
        formula = result.get('chemical_formula')
        space_group = result.get('space_group')
        ima_info = ima_db.get_mineral_info(name) if name else None
        if ima_info:
            ima_chem = ima_info.get('chemistry') or formula
            result['ima_chemistry'] = ima_chem
            result['ima_space_group'] = ima_info.get('space_group', space_group)
            result['ima_verified'] = True
            if not formula or formula in ('Unknown',):
                result['chemical_formula'] = ima_chem
        else:
            result['ima_verified'] = False
        return result

    def search_by_peaks(self, experimental_peaks: Dict,
                       tolerance: float = 0.2,
                       min_matches: int = 3,
                       intensity_weight: float = 0.3,
                       max_results: int = 50,
                       ambient_only: bool = True,
                       candidate_ids: Optional[List[int]] = None) -> List[Dict]:
        """
        Search for phases based on peak positions and intensities.

        `candidate_ids` limits scoring to a pre-screened pool (e.g. from the
        fast index). Without it, every ambient Cu Kα pattern is scored.
        """
        n_exp = len(experimental_peaks['two_theta'])
        scope = (f"{len(candidate_ids)} screened candidates"
                 if candidate_ids is not None else "full database")
        print(f"🔍 Starting peak-based search ({scope})...")
        print(f"   Experimental peaks: {n_exp}")
        print(f"   Tolerance: ±{tolerance}°")
        print(f"   Min matches: {min_matches}")
        print(f"   Intensity weight: {intensity_weight}")

        exp_two_theta = np.asarray(experimental_peaks['two_theta'], dtype=float)
        exp_intensity = np.asarray(experimental_peaks['intensity'], dtype=float)
        exp_wavelength = experimental_peaks.get('wavelength', 1.5406)

        max_exp_intensity = float(np.max(exp_intensity)) if len(exp_intensity) else 1.0
        if max_exp_intensity <= 0:
            max_exp_intensity = 1.0
        norm_exp_intensity = exp_intensity / max_exp_intensity

        conn = sqlite3.connect(self.local_db.db_path)
        cursor = conn.cursor()

        results = []
        processed = 0
        t0 = time.time()

        for row in self._iter_reference_patterns(cursor, ambient_only, candidate_ids):
            (mineral_id, mineral_name, formula, space_group,
             cell_a, cell_b, cell_c, cell_alpha, cell_beta, cell_gamma,
             two_theta_json, intensities_json, d_spacings_json, ref_wavelength) = row

            try:
                theo_two_theta = parse_series(two_theta_json)
                theo_intensity = parse_series(intensities_json)
                if len(theo_two_theta) == 0 or len(theo_intensity) == 0:
                    processed += 1
                    continue

                theo_d_spacings = parse_series(d_spacings_json)
                theo_two_theta, theo_intensity = self._at_wavelength(
                    theo_two_theta, theo_intensity, theo_d_spacings,
                    ref_wavelength, exp_wavelength,
                )
                if len(theo_two_theta) == 0:
                    processed += 1
                    continue

                match_result = self._calculate_peak_match_score(
                    exp_two_theta, norm_exp_intensity,
                    theo_two_theta, theo_intensity,
                    tolerance, intensity_weight,
                    min_matches=min_matches,
                )

                if match_result['num_matches'] >= min_matches:
                    results.append({
                        'mineral_id': mineral_id,
                        'mineral_name': mineral_name,
                        'chemical_formula': formula,
                        'space_group': space_group,
                        'cell_a': cell_a,
                        'cell_b': cell_b,
                        'cell_c': cell_c,
                        'cell_alpha': cell_alpha,
                        'cell_beta': cell_beta,
                        'cell_gamma': cell_gamma,
                        'match_score': match_result['match_score'],
                        'intensity_score': match_result['intensity_score'],
                        'num_matches': match_result['num_matches'],
                        'coverage': match_result['coverage'],
                        'matched_peaks': match_result['matched_peaks'],
                        'search_method': 'peak_based',
                    })

                processed += 1
                if candidate_ids is None and processed % 1000 == 0:
                    print(f"   Processed {processed} minerals...")

            except Exception as e:
                print(f"   Error processing {mineral_name}: {e}")
                continue

        conn.close()

        results.sort(key=lambda x: x['match_score'], reverse=True)
        results = results[:max_results]
        for result in results:
            self._enrich_ima(result, self.ima_db)

        elapsed = time.time() - t0
        print(f"✅ Peak search complete: {len(results)} matches from {processed} "
              f"minerals in {elapsed:.2f}s")
        return results

    def search_by_correlation(self, experimental_pattern: Dict,
                            min_correlation: float = 0.5,
                            max_results: int = 50,
                            two_theta_range: Tuple[float, float] = None,
                            ambient_only: bool = True,
                            fast_search_engine=None) -> List[Dict]:
        """
        Search for phases using correlation of full diffraction patterns.

        When `fast_search_engine` has a loaded index, uses matrix cosine
        correlation (same backend as Ultra-Fast). Otherwise walks the DB with
        per-mineral Pearson on a reconstructed continuous pattern.
        """
        if (fast_search_engine is not None
                and getattr(fast_search_engine, 'search_index', None) is not None
                and two_theta_range is None):
            print("🔍 Correlation search via indexed matrix (ultra-fast path)...")
            return fast_search_engine.ultra_fast_correlation_search(
                experimental_pattern,
                min_correlation=min_correlation,
                max_results=max_results,
                ambient_only=ambient_only,
            )

        print(f"🔍 Starting correlation-based search (legacy full walk)...")
        print(f"   Experimental data points: {len(experimental_pattern['two_theta'])}")
        print(f"   Min correlation: {min_correlation}")

        exp_two_theta = np.asarray(experimental_pattern['two_theta'], dtype=float)
        exp_intensity = np.asarray(experimental_pattern['intensity'], dtype=float)
        exp_wavelength = experimental_pattern.get('wavelength', 1.5406)

        if two_theta_range:
            mask = (exp_two_theta >= two_theta_range[0]) & (exp_two_theta <= two_theta_range[1])
            exp_two_theta = exp_two_theta[mask]
            exp_intensity = exp_intensity[mask]
            print(f"   Applied 2θ range {two_theta_range[0]:.1f}° - {two_theta_range[1]:.1f}°")
            print(f"   Filtered data points: {len(exp_two_theta)}")

        max_i = float(np.max(exp_intensity)) if len(exp_intensity) else 1.0
        if max_i <= 0:
            max_i = 1.0
        exp_intensity = exp_intensity / max_i

        exp_interp = interp1d(exp_two_theta, exp_intensity,
                              bounds_error=False, fill_value=0, kind='linear')

        conn = sqlite3.connect(self.local_db.db_path)
        cursor = conn.cursor()

        results = []
        processed = 0
        t0 = time.time()

        for row in self._iter_reference_patterns(cursor, ambient_only):
            (mineral_id, mineral_name, formula, space_group,
             cell_a, cell_b, cell_c, cell_alpha, cell_beta, cell_gamma,
             two_theta_json, intensities_json, d_spacings_json, ref_wavelength) = row

            try:
                theo_two_theta = parse_series(two_theta_json)
                theo_intensity = parse_series(intensities_json)
                if len(theo_two_theta) == 0 or len(theo_intensity) == 0:
                    processed += 1
                    continue

                theo_d_spacings = parse_series(d_spacings_json)
                theo_two_theta, theo_intensity = self._at_wavelength(
                    theo_two_theta, theo_intensity, theo_d_spacings,
                    ref_wavelength, exp_wavelength,
                )
                if len(theo_two_theta) == 0:
                    processed += 1
                    continue

                correlation_result = self._calculate_pattern_correlation(
                    exp_two_theta, exp_intensity, exp_interp,
                    theo_two_theta, theo_intensity,
                    two_theta_range
                )

                if correlation_result['correlation'] >= min_correlation:
                    results.append({
                        'mineral_id': mineral_id,
                        'mineral_name': mineral_name,
                        'chemical_formula': formula,
                        'space_group': space_group,
                        'cell_a': cell_a,
                        'cell_b': cell_b,
                        'cell_c': cell_c,
                        'cell_alpha': cell_alpha,
                        'cell_beta': cell_beta,
                        'cell_gamma': cell_gamma,
                        'correlation': correlation_result['correlation'],
                        'r_squared': correlation_result['r_squared'],
                        'overlap_fraction': correlation_result['overlap_fraction'],
                        'rms_error': correlation_result['rms_error'],
                        'search_method': 'correlation_based',
                    })

                processed += 1
                if processed % 1000 == 0:
                    print(f"   Processed {processed} minerals...")

            except Exception as e:
                print(f"   Error processing {mineral_name}: {e}")
                continue

        conn.close()

        results.sort(key=lambda x: x['correlation'], reverse=True)
        results = results[:max_results]
        for result in results:
            self._enrich_ima(result, self.ima_db)

        elapsed = time.time() - t0
        print(f"✅ Correlation search complete: {len(results)} matches from "
              f"{processed} minerals in {elapsed:.2f}s")
        return results

    @staticmethod
    def fuse_peak_correlation(peak_results: List[Dict],
                              correlation_results: List[Dict],
                              peak_weight: float = 0.6,
                              correlation_weight: float = 0.4,
                              max_results: int = 30) -> List[Dict]:
        """Weighted fuse of peak-match and correlation hit lists by mineral_id."""
        combined_results: Dict[int, Dict] = {}

        for result in peak_results:
            mineral_id = result['mineral_id']
            combined_results[mineral_id] = result.copy()
            combined_results[mineral_id]['peak_score'] = result.get('match_score', 0.0)
            combined_results[mineral_id]['correlation_score'] = 0.0

        for result in correlation_results:
            mineral_id = result['mineral_id']
            if mineral_id in combined_results:
                combined_results[mineral_id]['correlation_score'] = result.get('correlation', 0.0)
                if 'r_squared' in result:
                    combined_results[mineral_id]['r_squared'] = result['r_squared']
            else:
                combined_results[mineral_id] = result.copy()
                combined_results[mineral_id]['peak_score'] = 0.0
                combined_results[mineral_id]['correlation_score'] = result.get('correlation', 0.0)

        final_results = []
        for result in combined_results.values():
            peak_score = result.get('peak_score', 0.0)
            corr_score = result.get('correlation_score', 0.0)
            result['combined_score'] = (
                peak_weight * peak_score + correlation_weight * corr_score
            )
            result['search_method'] = 'combined'
            final_results.append(result)

        final_results.sort(key=lambda x: x['combined_score'], reverse=True)
        return final_results[:max_results]

    def combined_search(self, experimental_data: Dict,
                       peak_tolerance: float = 0.2,
                       min_correlation: float = 0.3,
                       peak_weight: float = 0.6,
                       correlation_weight: float = 0.4,
                       max_results: int = 30,
                       full_pattern: Optional[Dict] = None,
                       ambient_only: bool = True,
                       fast_search_engine=None,
                       candidate_ids: Optional[List[int]] = None) -> List[Dict]:
        """
        Combined search using both peak-based and correlation-based methods.

        Pass `fast_search_engine` (with index) and/or `candidate_ids` to avoid
        dual full-database walks.
        """
        print(f"🔍 Starting combined search (peak + correlation)...")

        peak_results = self.search_by_peaks(
            experimental_data,
            tolerance=peak_tolerance,
            min_matches=2,
            max_results=max(100, max_results * 2),
            ambient_only=ambient_only,
            candidate_ids=candidate_ids,
        )

        correlation_results = self.search_by_correlation(
            full_pattern if full_pattern is not None else experimental_data,
            min_correlation=min_correlation,
            max_results=max(100, max_results * 2),
            ambient_only=ambient_only,
            fast_search_engine=fast_search_engine,
        )

        final_results = self.fuse_peak_correlation(
            peak_results, correlation_results,
            peak_weight=peak_weight,
            correlation_weight=correlation_weight,
            max_results=max_results,
        )
        print(f"✅ Combined search complete: {len(final_results)} results")
        return final_results

    def ensemble_search(self, experimental_data: Dict,
                        methods: Optional[List[str]] = None,
                        max_results: int = 50,
                        **kwargs) -> List[Dict]:
        """
        Run multiple search methods and fuse scores by mineral_id.

        methods: subset of 'peaks', 'correlation', 'combined', 'ultrafast'
        For ultrafast / indexed correlation, pass fast_search_engine= in kwargs.
        Pass candidate_ids= to score only a screened peak pool.

        When both 'correlation' and 'ultrafast' are requested and an index is
        loaded, only ultrafast runs — they share the same matrix backend.
        """
        methods = list(methods or ['peaks', 'correlation', 'ultrafast'])
        fused: Dict[int, Dict] = {}
        full_pattern = kwargs.get('full_pattern') or experimental_data
        ambient_only = kwargs.get('ambient_only', True)
        fast_engine = kwargs.get('fast_search_engine')
        candidate_ids = kwargs.get('candidate_ids')
        has_index = (
            fast_engine is not None
            and getattr(fast_engine, 'search_index', None) is not None
        )

        # Indexed cosine already covers the correlation leg
        if has_index and 'correlation' in methods and 'ultrafast' in methods:
            methods = [m for m in methods if m != 'correlation']
        elif has_index and 'correlation' in methods and 'ultrafast' not in methods:
            methods = [('ultrafast' if m == 'correlation' else m) for m in methods]

        if 'peaks' in methods and experimental_data.get('two_theta') is not None:
            for r in self.search_by_peaks(
                experimental_data,
                tolerance=kwargs.get('peak_tolerance', 0.2),
                min_matches=kwargs.get('min_matches', 2),
                max_results=max_results * 2,
                ambient_only=ambient_only,
                candidate_ids=candidate_ids,
            ):
                mid = r['mineral_id']
                entry = fused.setdefault(mid, {**r, 'method_scores': {}})
                entry['method_scores']['peaks'] = r.get('match_score', 0.0)
                entry.update({k: v for k, v in r.items() if k != 'method_scores'})

        if 'correlation' in methods:
            for r in self.search_by_correlation(
                full_pattern,
                min_correlation=kwargs.get('min_correlation', 0.25),
                max_results=max_results * 2,
                ambient_only=ambient_only,
                fast_search_engine=fast_engine,
            ):
                mid = r['mineral_id']
                entry = fused.setdefault(mid, {**r, 'method_scores': {}})
                entry['method_scores']['correlation'] = r.get('correlation', 0.0)
                for k, v in r.items():
                    if k != 'method_scores':
                        entry[k] = v

        if 'combined' in methods:
            for r in self.combined_search(
                experimental_data,
                peak_tolerance=kwargs.get('peak_tolerance', 0.2),
                min_correlation=kwargs.get('min_correlation', 0.25),
                max_results=max_results * 2,
                full_pattern=full_pattern,
                ambient_only=ambient_only,
                fast_search_engine=fast_engine,
                candidate_ids=candidate_ids,
            ):
                mid = r['mineral_id']
                entry = fused.setdefault(mid, {**r, 'method_scores': {}})
                entry['method_scores']['combined'] = r.get('combined_score', 0.0)
                for k, v in r.items():
                    if k != 'method_scores':
                        entry[k] = v

        if 'ultrafast' in methods and fast_engine is not None:
            for r in fast_engine.ultra_fast_correlation_search(
                full_pattern,
                min_correlation=kwargs.get('min_correlation', 0.25),
                max_results=max_results * 2,
                ambient_only=ambient_only,
            ):
                mid = r['mineral_id']
                entry = fused.setdefault(mid, {**r, 'method_scores': {}})
                entry['method_scores']['ultrafast'] = r.get('correlation', 0.0)
                for k, v in r.items():
                    if k != 'method_scores':
                        entry[k] = v

        results = []
        for mid, entry in fused.items():
            scores = list(entry.get('method_scores', {}).values())
            if not scores:
                continue
            entry['ensemble_score'] = float(max(scores))
            entry['ensemble_mean'] = float(np.mean(scores))
            entry['combined_score'] = entry['ensemble_score']
            entry['search_method'] = 'ensemble'
            results.append(entry)

        results.sort(key=lambda x: x['ensemble_score'], reverse=True)
        print(f"✅ Ensemble search complete: {len(results)} fused results")
        return results[:max_results]

    def _calculate_peak_match_score(self, exp_two_theta: np.ndarray, exp_intensity: np.ndarray,
                                   theo_two_theta: np.ndarray, theo_intensity: np.ndarray,
                                   tolerance: float, intensity_weight: float,
                                   min_matches: int = 0) -> Dict:
        """
        Peak-based matching score.

        Experimental peaks are few; theoretical lines are many. Matching uses
        binary search on sorted experimental 2θ so each theo line is O(log n)
        instead of a full scan. When `min_matches` is set, returns early if
        too few theo lines sit near any experimental peak.
        """
        empty = {
            'match_score': 0.0,
            'intensity_score': 0.0,
            'num_matches': 0,
            'coverage': 0.0,
            'matched_peaks': [],
        }
        if len(exp_two_theta) == 0 or len(theo_two_theta) == 0:
            return empty

        max_theo_intensity = float(np.max(theo_intensity)) if len(theo_intensity) else 1.0
        if max_theo_intensity <= 0:
            max_theo_intensity = 1.0
        norm_theo_intensity = theo_intensity / max_theo_intensity
        total_theo_intensity = float(np.sum(norm_theo_intensity))

        # Quick reject: not enough theo lines in the experimental window
        lo = float(np.min(exp_two_theta)) - tolerance
        hi = float(np.max(exp_two_theta)) + tolerance
        in_window = (theo_two_theta >= lo) & (theo_two_theta <= hi)
        if min_matches > 0 and int(np.count_nonzero(in_window)) < min_matches:
            return empty

        # Sort experimental peaks once for nearest-neighbour lookup
        order = np.argsort(exp_two_theta)
        exp_sorted = exp_two_theta[order]
        exp_int_sorted = exp_intensity[order]

        matches = []
        matched_exp_sorted = set()
        matched_theo_intensity = 0.0

        for theo_2theta, theo_int in zip(theo_two_theta, norm_theo_intensity):
            if theo_2theta < lo or theo_2theta > hi:
                continue
            # Same rule as before: absolute nearest experimental peak; if that
            # peak is already claimed, this theo line does not rematch
            j = int(np.searchsorted(exp_sorted, theo_2theta))
            best_j = None
            best_diff = tolerance + 1.0
            for cand in (j - 1, j):
                if 0 <= cand < len(exp_sorted):
                    diff = abs(float(exp_sorted[cand]) - float(theo_2theta))
                    if diff < best_diff:
                        best_diff = diff
                        best_j = cand
            if (best_j is None or best_diff > tolerance
                    or best_j in matched_exp_sorted):
                continue

            exp_int = float(exp_int_sorted[best_j])
            denom = max(exp_int, float(theo_int))
            intensity_sim = (min(exp_int, float(theo_int)) / denom) if denom > 0 else 0.0
            matches.append({
                'exp_2theta': float(exp_sorted[best_j]),
                'theo_2theta': float(theo_2theta),
                'exp_intensity': exp_int,
                'theo_intensity': float(theo_int),
                'difference': float(best_diff),
                'intensity_similarity': intensity_sim,
            })
            matched_exp_sorted.add(best_j)
            matched_theo_intensity += float(theo_int)

            if len(matched_exp_sorted) >= len(exp_sorted):
                break

        num_matches = len(matches)
        if min_matches > 0 and num_matches < min_matches:
            return empty

        n_exp = len(exp_two_theta)
        coverage = num_matches / n_exp if n_exp > 0 else 0.0
        position_score = num_matches / n_exp if n_exp > 0 else 0.0
        intensity_score = (
            matched_theo_intensity / total_theo_intensity
            if total_theo_intensity > 0 else 0.0
        )
        match_score = (
            (1 - intensity_weight) * position_score
            + intensity_weight * intensity_score
        )

        return {
            'match_score': match_score,
            'intensity_score': intensity_score,
            'num_matches': num_matches,
            'coverage': coverage,
            'matched_peaks': matches,
        }
    
    def _calculate_pattern_correlation(self, exp_two_theta: np.ndarray, exp_intensity: np.ndarray,
                                     exp_interp, theo_two_theta: np.ndarray, theo_intensity: np.ndarray,
                                     two_theta_range: Tuple[float, float] = None) -> Dict:
        """Calculate correlation between experimental and theoretical patterns"""
        
        # Determine common 2θ range
        if two_theta_range:
            min_2theta, max_2theta = two_theta_range
        else:
            min_2theta = max(np.min(exp_two_theta), np.min(theo_two_theta))
            max_2theta = min(np.max(exp_two_theta), np.max(theo_two_theta))
        
        # Create common 2θ grid
        common_2theta = np.linspace(min_2theta, max_2theta, 1000)
        
        # Interpolate experimental data
        exp_interp_values = exp_interp(common_2theta)
        
        # Generate theoretical pattern on same grid using pseudo-Voigt peaks
        theo_pattern = self._generate_continuous_pattern(
            theo_two_theta, theo_intensity, common_2theta, fwhm=0.1
        )
        
        # Normalize both patterns
        theo_pattern = theo_pattern / np.max(theo_pattern) if np.max(theo_pattern) > 0 else theo_pattern
        
        # Calculate correlation
        valid_mask = ~(np.isnan(exp_interp_values) | np.isnan(theo_pattern))
        if np.sum(valid_mask) < 10:  # Need minimum points for correlation
            return {'correlation': 0, 'r_squared': 0, 'overlap_fraction': 0, 'rms_error': 1}
        
        exp_valid = exp_interp_values[valid_mask]
        theo_valid = theo_pattern[valid_mask]
        
        # Pearson correlation
        correlation, _ = pearsonr(exp_valid, theo_valid)
        if np.isnan(correlation):
            correlation = 0
        
        # R-squared
        r_squared = correlation ** 2
        
        # RMS error
        rms_error = np.sqrt(np.mean((exp_valid - theo_valid) ** 2))
        
        # Overlap fraction
        overlap_fraction = np.sum(valid_mask) / len(common_2theta)
        
        return {
            'correlation': abs(correlation),  # Use absolute value
            'r_squared': r_squared,
            'overlap_fraction': overlap_fraction,
            'rms_error': rms_error
        }
    
    def _generate_continuous_pattern(self, two_theta_peaks: np.ndarray, intensities: np.ndarray,
                                   x_range: np.ndarray, fwhm: float = 0.1) -> np.ndarray:
        """Generate continuous pattern from peak positions using pseudo-Voigt profiles"""
        pattern = np.zeros_like(x_range)
        
        for center, intensity in zip(two_theta_peaks, intensities):
            if intensity > 0:
                # Pseudo-Voigt profile (30% Lorentzian, 70% Gaussian)
                sigma_g = fwhm / (2 * np.sqrt(2 * np.log(2)))
                gamma_l = fwhm / 2
                
                gaussian = np.exp(-0.5 * ((x_range - center) / sigma_g) ** 2)
                lorentzian = 1 / (1 + ((x_range - center) / gamma_l) ** 2)
                
                peak = intensity * (0.7 * gaussian + 0.3 * lorentzian)
                pattern += peak
        
        return pattern
    
    def _convert_wavelength(self, d_spacings: np.ndarray, target_wavelength: float) -> np.ndarray:
        """
        2θ for a set of d-spacings at the target wavelength, via Bragg's law.

        Reflections with no solution — d ≤ 0, or sin θ > 1 at this wavelength —
        come back as NaN rather than being dropped, so the result stays aligned
        with the intensities belonging to the same lines.
        """
        d = np.asarray(d_spacings, dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            sin_theta = np.where(d > 0, target_wavelength / (2.0 * d), np.nan)
        sin_theta = np.where(sin_theta <= 1.0, sin_theta, np.nan)
        return 2.0 * np.degrees(np.arcsin(sin_theta))
