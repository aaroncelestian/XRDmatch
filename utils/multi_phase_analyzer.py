"""
Multi-phase analysis system for sequential phase identification with residue analysis
"""

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional
import copy
from utils.quant_errors import format_weight

from .lebail_refinement import LeBailRefinement

class MultiPhaseAnalyzer:
    """
    Advanced multi-phase analysis system that performs sequential phase identification
    with residue-based analysis and overlapping peak handling
    """
    
    def __init__(self):
        self.identified_phases = []
        self.residue_history = []
        self.optimization_history = []
        self.lebail_engine = LeBailRefinement()
        self.refined_phases_cache = {}
        
    def joint_lebail_phase_identification(self, experimental_data: Dict,
                                          candidate_phases: List[Dict],
                                          max_phases: int = 5,
                                          min_delta_rwp: float = 2.0,
                                          min_scale: float = 0.05,
                                          residual_threshold: float = 0.05,
                                          fast_search_engine=None,
                                          residual_research: bool = True,
                                          polish: bool = True,
                                          min_proposal_score: float = 0.1,
                                          min_proposal_correlation: float = 0.05) -> Dict:
        """
        Multi-phase ID using trial joint Le Bail for accept/reject.

        Residual correlation is used only to propose the next candidate.
        A candidate is accepted only if trial joint refinement improves Rwp
        enough and the phase scale is significant. Optional final polish refine.

        The proposal score scales with a phase's share of the residue, so minor
        phases score low; drop `min_proposal_score` to zero when the caller has
        already vetted the candidates and wants every one trialled.
        """
        exp_two_theta = np.asarray(experimental_data['two_theta'], dtype=float)
        exp_intensity = np.asarray(experimental_data['intensity'], dtype=float)
        wavelength = experimental_data.get('wavelength', 1.5406)

        remaining = list(candidate_phases)
        all_candidates = list(candidate_phases)
        active = []
        excluded_names = set()
        trial_history = []
        current_rwp = None
        current_residue = exp_intensity.copy()
        residue_history = [current_residue.copy()]
        calculated_pattern = np.zeros_like(exp_intensity)

        print(f"Joint Le Bail multiphase ID: {len(remaining)} candidates, max_phases={max_phases}")

        for iteration in range(max_phases):
            residue_fraction = float(np.max(current_residue) / max(np.max(exp_intensity), 1e-12))
            if residue_fraction < residual_threshold:
                print(f"Residue fraction {residue_fraction:.3f} below threshold; stopping")
                break

            # Keep pool free of already-accepted mineral names
            remaining = self._exclude_minerals(remaining, excluded_names)

            # Optionally replenish / re-rank candidates from residual DB search
            if residual_research and fast_search_engine is not None and iteration > 0:
                try:
                    residual_pattern = {
                        'two_theta': exp_two_theta,
                        'intensity': np.maximum(current_residue, 0),
                        'wavelength': wavelength
                    }
                    new_hits = fast_search_engine.ultra_fast_correlation_search(
                        residual_pattern, min_correlation=0.25, max_results=30
                    )
                    remaining = self._merge_residual_hits(
                        remaining, new_hits, active, all_candidates=all_candidates
                    )
                    remaining = self._exclude_minerals(remaining, excluded_names)
                except Exception as e:
                    print(f"Residual re-search skipped: {e}")

            proposal, score, _ = self._find_best_phase_for_residue(
                exp_two_theta, current_residue, remaining, wavelength,
                excluded_names=excluded_names,
                min_correlation=min_proposal_correlation,
            )
            if proposal is None or score < min_proposal_score:
                print(f"No suitable proposal (score={score:.3f}); stopping")
                break

            phase_name = self._phase_name(proposal)
            print(f"\n=== Trial {iteration + 1}: propose {phase_name} (corr={score:.3f}) ===")

            trial_set = active + [proposal]
            trial_result = self._run_joint_refine(
                experimental_data, trial_set, mode='trial'
            )
            if trial_result is None:
                remaining = self._remove_phase(remaining, proposal)
                continue

            trial_rwp = trial_result['final_r_factors']['Rwp']
            trial_scales = [
                p['parameters'].get('scale_factor', 0.0)
                for p in trial_result['refined_phases']
            ]
            new_scale = trial_scales[-1] if trial_scales else 0.0

            baseline = current_rwp if current_rwp is not None else float('inf')
            delta = baseline - trial_rwp if np.isfinite(baseline) else float('inf')
            accept = (delta >= min_delta_rwp or current_rwp is None) and new_scale >= min_scale

            trial_history.append({
                'phase': phase_name,
                'proposed_score': score,
                'rwp': trial_rwp,
                'delta_rwp': delta if np.isfinite(delta) else None,
                'scale': new_scale,
                'accepted': accept
            })

            remaining = self._remove_phase(remaining, proposal)

            if not accept:
                print(f"Reject {phase_name}: ΔRwp={delta if np.isfinite(delta) else 'n/a'}, scale={new_scale:.3f}")
                continue

            print(f"Accept {phase_name}: Rwp={trial_rwp:.2f}% "
                  f"(Δ={f'{delta:.2f}' if np.isfinite(delta) else 'init'}), "
                  f"scale={new_scale:.3f}")
            active.append(proposal)
            excluded_names.add(self._mineral_key(proposal))
            # Drop every DB entry for this mineral (not just this id)
            remaining = self._exclude_minerals(remaining, excluded_names)
            current_rwp = trial_rwp
            calculated_pattern = trial_result['calculated_pattern']
            # Both patterns are on normalized 0-100 in engine; map residual to original units
            calc_norm = trial_result['calculated_pattern']
            exp_norm = trial_result['experimental_intensity']
            if len(calc_norm) == len(exp_norm) and np.max(exp_norm) > 0:
                resid_norm = np.maximum(exp_norm - calc_norm, 0)
                current_residue = resid_norm / 100.0 * np.max(exp_intensity)
            residue_history.append(current_residue.copy())

        # Final polish on accepted set
        polish_results = None
        if polish and active:
            print("\n=== Polish refine on accepted phase set ===")
            polish_results = self._run_joint_refine(
                experimental_data, active, mode='polish'
            )

        identified_phases = []
        source_results = polish_results or (
            self._run_joint_refine(experimental_data, active, mode='trial') if active else None
        )
        score_by_name = {
            t['phase']: t['proposed_score']
            for t in trial_history if t.get('accepted')
        }
        max_exp = float(np.max(exp_intensity)) if np.max(exp_intensity) > 0 else 1.0
        if source_results:
            phase_patterns = source_results.get('phase_patterns') or []
            # Rebuild contributions from refined phases
            for i, refined in enumerate(source_results['refined_phases']):
                phase_src = active[i] if i < len(active) else refined.get('data', {})
                phase_data = phase_src.get('phase', phase_src) if isinstance(phase_src, dict) else {}
                if 'phase' in phase_src:
                    phase_data = phase_src['phase']
                elif 'data' in refined and 'phase' in refined['data']:
                    phase_data = refined['data']['phase']

                # Ensure rir propagates
                if 'rir' not in phase_data and isinstance(phase_src, dict):
                    phase_data = dict(phase_data)
                    phase_data['rir'] = phase_src.get('rir') or phase_src.get('phase', {}).get('rir')

                scale = refined['parameters'].get('scale_factor', 1.0)
                theo = refined.get('theoretical_peaks') or phase_src.get('theoretical_peaks', {})
                imax = float(np.max(theo.get('intensity', [0]))) if theo else 0.0

                # Map normalized (0-100) phase pattern back to experimental intensity units
                if i < len(phase_patterns) and phase_patterns[i] is not None:
                    contribution = np.asarray(phase_patterns[i], dtype=float) / 100.0 * max_exp
                else:
                    contribution = np.zeros_like(exp_intensity)

                identified_phases.append({
                    'phase': phase_data,
                    'theoretical_peaks': theo,
                    'match_score': score_by_name.get(phase_data.get('mineral', ''), 0.0),
                    'optimized_scaling': scale,
                    'initial_scaling': scale,
                    'iteration': i + 1,
                    'contribution': contribution,
                    'integrated_proxy': scale * max(imax, 1.0),
                    'rir': phase_data.get('rir'),
                    'lebail_params': refined['parameters']
                })

            if len(source_results['calculated_pattern']) == len(exp_intensity):
                calculated_pattern = source_results['calculated_pattern']
                current_residue = np.maximum(
                    source_results['experimental_intensity'] - calculated_pattern, 0
                )
                current_residue = current_residue / 100.0 * max_exp

        result = {
            'identified_phases': identified_phases,
            'residue_history': residue_history,
            'final_residue': current_residue,
            'experimental_data': experimental_data,
            'residue_fraction': float(np.max(current_residue) / max(np.max(exp_intensity), 1e-12)),
            'lebail_refinement': polish_results or source_results,
            'trial_history': trial_history,
            'method': 'joint_lebail',
            'final_rwp': (polish_results or source_results or {}).get('final_r_factors', {}).get('Rwp')
                        if (polish_results or source_results) else current_rwp
        }
        result['rir_wt_percent'] = self.calculate_rir_weight_percents(result)
        return result

    def _run_joint_refine(self, experimental_data: Dict, phase_list: List[Dict],
                          mode: str = 'trial') -> Optional[Dict]:
        """Run joint Le Bail/trial refine on a phase list"""
        try:
            engine = LeBailRefinement()
            engine.set_experimental_data(
                np.asarray(experimental_data['two_theta'], dtype=float),
                np.asarray(experimental_data['intensity'], dtype=float),
                two_theta_range=experimental_data.get('two_theta_range'),
                wavelength=experimental_data.get('wavelength'),
            )
            for phase in phase_list:
                phase_payload = {
                    'phase': phase.get('phase', phase),
                    'theoretical_peaks': phase.get('theoretical_peaks')
                }
                if phase_payload['theoretical_peaks'] is None:
                    continue
                init = {
                    'refine_cell': mode == 'polish',
                    'refine_profile': mode == 'polish',
                    'refine_scale': True,
                    'refine_strain': mode == 'polish',
                    'u_param': 0.01,
                    'v_param': -0.001,
                    'w_param': 0.015,
                }
                engine.add_phase(phase_payload, init)

            if not engine.phases:
                return None

            max_iter = 3 if mode == 'trial' else 12
            results = engine.refine_phases(
                max_iterations=max_iter,
                mode=mode,
                staged_refinement=(mode == 'polish'),
                quiet=(mode == 'trial')
            )
            # Per-phase calculated patterns on the engine's 0-100 intensity scale
            results['phase_patterns'] = [
                engine._calculate_phase_pattern(i, engine.phases[i]['parameters'])
                for i in range(len(engine.phases))
            ]
            return results
        except Exception as e:
            print(f"Joint refine failed ({mode}): {e}")
            return None

    def _phase_name(self, phase: Dict) -> str:
        if 'phase' in phase:
            return phase['phase'].get('mineral', 'Unknown')
        return phase.get('mineral', phase.get('mineral_name', 'Unknown'))

    def _mineral_key(self, phase: Dict) -> str:
        """Normalized mineral name for duplicate exclusion"""
        return str(self._phase_name(phase)).strip().lower()

    def _phase_id(self, phase: Dict):
        if 'phase' in phase:
            return phase['phase'].get('id')
        return phase.get('id', phase.get('mineral_id'))

    def _exclude_minerals(self, candidates: List[Dict], excluded_names: set) -> List[Dict]:
        """Drop candidates whose mineral name is already accepted"""
        return [p for p in candidates if self._mineral_key(p) not in excluded_names]

    def _remove_phase(self, candidates: List[Dict], phase: Dict) -> List[Dict]:
        """Remove this id and every entry with the same mineral name"""
        pid = self._phase_id(phase)
        key = self._mineral_key(phase)
        return [
            p for p in candidates
            if self._phase_id(p) != pid and self._mineral_key(p) != key
        ]

    def _merge_residual_hits(self, remaining: List[Dict], hits: List[Dict],
                             active: List[Dict],
                             all_candidates: Optional[List[Dict]] = None) -> List[Dict]:
        """
        Re-rank remaining candidates using residual search scores.
        Also pull in other already-loaded candidates that match residual hits
        (must already have theoretical_peaks).
        """
        excluded = {self._mineral_key(p) for p in active}
        hit_scores = {}
        for hit in hits:
            name = str(hit.get('mineral_name', '')).strip().lower()
            if not name or name in excluded:
                continue
            hit_scores[name] = max(hit_scores.get(name, 0.0), float(hit.get('correlation', 0.0)))
            hid = hit.get('mineral_id', hit.get('id'))
            if hid is not None:
                hit_scores[f'id:{hid}'] = float(hit.get('correlation', 0.0))

        pool = list(remaining)
        if all_candidates:
            rem_ids = {self._phase_id(p) for p in remaining}
            for cand in all_candidates:
                if self._mineral_key(cand) in excluded:
                    continue
                if self._phase_id(cand) in rem_ids:
                    continue
                if not cand.get('theoretical_peaks'):
                    continue
                key = self._mineral_key(cand)
                if key in hit_scores or f'id:{self._phase_id(cand)}' in hit_scores:
                    pool.append(cand)

        # Sort by residual hit score when available, else keep order
        def sort_key(p):
            key = self._mineral_key(p)
            pid = self._phase_id(p)
            return max(hit_scores.get(key, 0.0), hit_scores.get(f'id:{pid}', 0.0))

        pool.sort(key=sort_key, reverse=True)
        return pool

    def calculate_rir_weight_percents(self, multi_phase_result: Dict) -> Dict[str, Optional[float]]:
        """
        Chung RIR quantification: w_i = (I_i / RIR_i) / sum(I_j / RIR_j)
        I_i uses integrated_proxy (scale * Imax) from joint fit.
        Phases missing RIR are marked None and excluded from the sum.
        """
        identified = multi_phase_result.get('identified_phases', [])
        weights = {}
        terms = []
        for phase_result in identified:
            phase = phase_result.get('phase', {})
            name = phase.get('mineral', 'Unknown')
            rir = phase_result.get('rir', phase.get('rir'))
            intensity = phase_result.get('integrated_proxy')
            if intensity is None:
                intensity = phase_result.get('optimized_scaling', 0.0) * 100.0
            if rir is None or rir <= 0:
                weights[name] = None
                continue
            terms.append((name, float(intensity) / float(rir)))

        total = sum(t for _, t in terms)
        for name, term in terms:
            weights[name] = (100.0 * term / total) if total > 0 else 0.0
        return weights

    def sequential_phase_identification(self, experimental_data: Dict,
                                     candidate_phases: List[Dict],
                                     max_phases: int = 5,
                                     residue_threshold: float = 0.05,
                                     use_lebail: bool = True) -> Dict:
        """
        Legacy sequential scale-and-subtract identification.
        Prefer joint_lebail_phase_identification for overlapping peaks.
        """
        
        # Initialize with original experimental data
        current_residue = experimental_data['intensity'].copy()
        exp_two_theta = experimental_data['two_theta']
        
        identified_phases = []
        residue_history = [current_residue.copy()]
        
        print(f"Starting sequential phase identification with {len(candidate_phases)} candidates")
        print(f"Initial pattern intensity: max={np.max(current_residue):.0f}, mean={np.mean(current_residue):.0f}")
        
        for iteration in range(max_phases):
            print(f"\n=== Phase Identification Iteration {iteration + 1} ===")
            
            # Calculate current residue statistics
            max_residue = np.max(current_residue)
            mean_residue = np.mean(current_residue)
            residue_fraction = max_residue / np.max(experimental_data['intensity'])
            
            print(f"Current residue: max={max_residue:.0f}, mean={mean_residue:.0f}, fraction={residue_fraction:.3f}")
            
            # Check if residue is below threshold
            if residue_fraction < residue_threshold:
                print(f"Residue fraction {residue_fraction:.3f} below threshold {residue_threshold}")
                break
                
            # Find best matching phase for current residue
            best_phase, best_score, best_scaling = self._find_best_phase_for_residue(
                exp_two_theta, current_residue, candidate_phases, experimental_data['wavelength']
            )
            
            if best_phase is None or best_score < 0.1:
                print(f"No suitable phase found (best score: {best_score:.3f})")
                break
                
            # Get phase name for logging
            if 'phase' in best_phase:
                phase_name = best_phase['phase'].get('mineral', 'Unknown')
            else:
                phase_name = best_phase.get('mineral', 'Unknown')
            print(f"Best phase: {phase_name} (score: {best_score:.3f}, scaling: {best_scaling:.3f})")
            
            # Generate theoretical pattern for best phase
            theoretical_pattern = self._generate_theoretical_pattern(
                best_phase, experimental_data['wavelength'], exp_two_theta
            )
            
            if theoretical_pattern is None:
                print("Failed to generate theoretical pattern")
                continue
                
            # Optimize phase scaling and subtract from residue
            optimized_scaling, subtracted_pattern = self._optimize_and_subtract_phase(
                exp_two_theta, current_residue, theoretical_pattern, best_scaling
            )
            
            # Store identified phase with optimization results
            # Handle different phase data structures
            if 'phase' in best_phase:
                phase_data = best_phase['phase']
            else:
                phase_data = best_phase
                
            phase_result = {
                'phase': phase_data,
                'theoretical_peaks': best_phase.get('theoretical_peaks'),
                'match_score': best_score,
                'optimized_scaling': optimized_scaling,
                'initial_scaling': best_scaling,
                'iteration': iteration + 1,
                'residue_before': current_residue.copy(),
                'contribution': current_residue - subtracted_pattern,
                'rir': phase_data.get('rir') if isinstance(phase_data, dict) else None,
                'integrated_proxy': optimized_scaling * float(np.max(best_phase.get('theoretical_peaks', {}).get('intensity', [100]) or [100]))
            }
            
            identified_phases.append(phase_result)
            
            # Update residue for next iteration
            current_residue = subtracted_pattern
            residue_history.append(current_residue.copy())
            
            # Remove this phase from candidates to avoid re-identification
            # Handle different phase data structures for ID comparison
            if 'phase' in best_phase:
                best_phase_id = best_phase['phase'].get('id')
            else:
                best_phase_id = best_phase.get('id')
                
            def get_phase_id(p):
                if 'phase' in p:
                    return p['phase'].get('id')
                else:
                    return p.get('id')
                    
            candidate_phases = [p for p in candidate_phases if get_phase_id(p) != best_phase_id]
            
            print(f"Phase subtracted. New residue max: {np.max(current_residue):.0f}")
            
        print(f"\nSequential identification complete: {len(identified_phases)} phases identified")
        
        # Perform Le Bail refinement on identified phases if requested
        refinement_results = None
        if use_lebail and identified_phases:
            print("\n=== Starting Le Bail Refinement ===")
            refinement_results = self.perform_lebail_refinement(
                experimental_data, identified_phases
            )
            
        result = {
            'identified_phases': identified_phases,
            'residue_history': residue_history,
            'final_residue': current_residue,
            'experimental_data': experimental_data,
            'residue_fraction': np.max(current_residue) / np.max(experimental_data['intensity']),
            'lebail_refinement': refinement_results,
            'method': 'sequential_residual'
        }
        result['rir_wt_percent'] = self.calculate_rir_weight_percents(result)
        return result
    
    def _find_best_phase_for_residue(self, exp_two_theta: np.ndarray, 
                                   current_residue: np.ndarray,
                                   candidate_phases: List[Dict],
                                   wavelength: float,
                                   excluded_names: Optional[set] = None,
                                   min_correlation: float = 0.05) -> Tuple[Optional[Dict], float, float]:
        """
        Find the phase that best explains the current residue.
        Score is residual-weighted: correlation × fraction of residue intensity explained.
        Already-accepted mineral names are skipped.
        """
        best_phase = None
        best_score = 0.0
        best_scaling = 1.0
        excluded_names = excluded_names or set()
        residue_sum = float(np.sum(np.maximum(current_residue, 0)))
        if residue_sum <= 0:
            return None, 0.0, 1.0
        
        for phase in candidate_phases:
            if self._mineral_key(phase) in excluded_names:
                continue
            # Skip candidates without theoretical peaks (can't trial-refine)
            if not phase.get('theoretical_peaks'):
                continue
            theoretical_pattern = self._generate_theoretical_pattern(
                phase, wavelength, exp_two_theta
            )
            
            if theoretical_pattern is None:
                continue
                
            correlation, optimal_scaling = self._calculate_residue_correlation(
                exp_two_theta, current_residue, theoretical_pattern
            )
            if correlation < min_correlation:
                continue

            # How much residual intensity would this phase remove (non-negative clamp)
            scaled = theoretical_pattern * optimal_scaling
            if np.max(scaled) > 0 and np.max(current_residue) > 0:
                # Align scale so theo max maps into residue units via LS scaling already
                # _calculate_residue_correlation scales on normalized patterns; remap:
                norm_res = current_residue / np.max(current_residue)
                norm_theo = theoretical_pattern / np.max(theoretical_pattern)
                scaled_res_units = norm_theo * optimal_scaling * np.max(current_residue)
                explained = float(np.sum(np.minimum(scaled_res_units, np.maximum(current_residue, 0))))
                explained_frac = explained / residue_sum
            else:
                explained_frac = 0.0

            # Residual-first score: emphasize unexplained intensity covered
            score = 0.35 * correlation + 0.65 * explained_frac
            
            if score > best_score:
                best_score = score
                best_phase = phase
                best_scaling = optimal_scaling
                
        return best_phase, best_score, best_scaling
    
    def _calculate_residue_correlation(self, exp_two_theta: np.ndarray,
                                     residue: np.ndarray,
                                     theoretical_pattern: np.ndarray) -> Tuple[float, float]:
        """
        Calculate correlation between residue and theoretical pattern with optimal scaling
        """
        if len(theoretical_pattern) == 0 or np.max(theoretical_pattern) == 0:
            return 0.0, 1.0
            
        # Normalize patterns
        norm_residue = residue / np.max(residue) if np.max(residue) > 0 else residue
        norm_theoretical = theoretical_pattern / np.max(theoretical_pattern)
        
        # Find optimal scaling using least squares
        def objective(scaling):
            scaled_theoretical = norm_theoretical * scaling[0]
            # Only consider positive residue regions
            mask = norm_residue > 0.01 * np.max(norm_residue)
            if np.sum(mask) < 10:
                return 1.0
            return np.sum((norm_residue[mask] - scaled_theoretical[mask]) ** 2)
        
        # Optimize scaling factor
        result = minimize(objective, [1.0], bounds=[(0.1, 10.0)], method='L-BFGS-B')
        optimal_scaling = result.x[0]
        
        # Calculate correlation with optimal scaling
        scaled_theoretical = norm_theoretical * optimal_scaling
        
        # Calculate correlation coefficient
        mask = (norm_residue > 0.01 * np.max(norm_residue)) & (scaled_theoretical > 0.01 * np.max(scaled_theoretical))
        if np.sum(mask) < 10:
            return 0.0, optimal_scaling
            
        correlation = np.corrcoef(norm_residue[mask], scaled_theoretical[mask])[0, 1]
        if np.isnan(correlation):
            correlation = 0.0
            
        return abs(correlation), optimal_scaling
    
    def _generate_theoretical_pattern(self, phase_result: Dict, 
                                    wavelength: float,
                                    exp_two_theta: np.ndarray) -> Optional[np.ndarray]:
        """
        Generate continuous theoretical pattern from phase data
        """
        if 'theoretical_peaks' not in phase_result:
            return None
            
        theo_peaks = phase_result['theoretical_peaks']
        if len(theo_peaks.get('two_theta', [])) == 0:
            return None
            
        # Use pseudo-Voigt profiles to generate continuous pattern
        return self._generate_pseudo_voigt_pattern(
            theo_peaks['two_theta'],
            theo_peaks['intensity'],
            exp_two_theta,
            fwhm=0.1
        )
    
    def _generate_pseudo_voigt_pattern(self, peak_positions: np.ndarray,
                                     peak_intensities: np.ndarray,
                                     x_range: np.ndarray,
                                     fwhm: float = 0.1) -> np.ndarray:
        """
        Generate continuous pattern using pseudo-Voigt peak profiles
        """
        pattern = np.zeros_like(x_range)
        
        for center, intensity in zip(peak_positions, peak_intensities):
            if intensity > 0:
                # Pseudo-Voigt profile (30% Lorentzian, 70% Gaussian)
                sigma_g = fwhm / (2 * np.sqrt(2 * np.log(2)))
                gamma_l = fwhm / 2
                
                gaussian = np.exp(-0.5 * ((x_range - center) / sigma_g) ** 2)
                lorentzian = 1 / (1 + ((x_range - center) / gamma_l) ** 2)
                
                peak = intensity * (0.7 * gaussian + 0.3 * lorentzian)
                pattern += peak
                
        return pattern
    
    def _optimize_and_subtract_phase(self, exp_two_theta: np.ndarray,
                                   current_residue: np.ndarray,
                                   theoretical_pattern: np.ndarray,
                                   initial_scaling: float) -> Tuple[float, np.ndarray]:
        """
        Optimize phase scaling and subtract from residue with overlap handling
        """
        
        def objective(scaling):
            scaled_theoretical = theoretical_pattern * scaling[0]
            # Prevent negative residues (physical constraint)
            subtracted = np.maximum(current_residue - scaled_theoretical, 0)
            # Minimize remaining intensity while preventing over-subtraction
            penalty = np.sum(np.maximum(scaled_theoretical - current_residue, 0) ** 2)
            return np.sum(subtracted ** 2) + 10 * penalty
        
        # Optimize scaling with physical constraints
        result = minimize(
            objective, 
            [initial_scaling], 
            bounds=[(0.01, 5.0)], 
            method='L-BFGS-B'
        )
        
        optimized_scaling = result.x[0]
        
        # Apply optimized subtraction
        scaled_theoretical = theoretical_pattern * optimized_scaling
        subtracted_residue = np.maximum(current_residue - scaled_theoretical, 0)
        
        return optimized_scaling, subtracted_residue
    
    @staticmethod
    def _refined_weight(multi_phase_result: Dict, name: str) -> Optional[Dict]:
        """The Le Bail summary row for this mineral, when the refinement has one."""
        lebail = multi_phase_result.get("lebail_refinement") or {}
        rows = []
        if isinstance(lebail, dict):
            rows = list(lebail.get("phase_summary") or [])
            inner = lebail.get("refinement_results") or {}
            if isinstance(inner, dict):
                rows.extend(inner.get("phase_summary") or [])
        for row in rows:
            if row.get("name") == name:
                return row
        return None

    def calculate_phase_fractions(self, multi_phase_result: Dict) -> Dict[str, float]:
        """
        Prefer Chung RIR wt% when available; fall back to intensity contribution.
        """
        rir_wts = multi_phase_result.get('rir_wt_percent')
        if not rir_wts:
            rir_wts = self.calculate_rir_weight_percents(multi_phase_result)

        # If any phase has RIR, return RIR-based fractions (as 0-1), skipping None
        if any(v is not None for v in rir_wts.values()):
            out = {}
            for name, wt in rir_wts.items():
                if wt is None:
                    continue
                out[name] = wt / 100.0
            if out:
                return out

        identified_phases = multi_phase_result.get('identified_phases', [])
        if not identified_phases:
            return {}

        phase_contributions = {}
        total_contribution = 0.0
        for phase_result in identified_phases:
            if phase_result.get('contribution') is not None:
                contribution = float(np.sum(phase_result['contribution']))
            else:
                contribution = float(phase_result.get('integrated_proxy',
                                                      phase_result.get('optimized_scaling', 0.0)))
            phase_name = phase_result['phase'].get('mineral', 'Unknown')
            phase_contributions[phase_name] = contribution
            total_contribution += contribution

        return {
            name: (c / total_contribution if total_contribution > 0 else 0.0)
            for name, c in phase_contributions.items()
        }
    
    def generate_residue_analysis_report(self, multi_phase_result: Dict) -> str:
        """
        Generate detailed analysis report
        """
        identified_phases = multi_phase_result['identified_phases']
        final_residue_fraction = multi_phase_result['residue_fraction']
        
        report = []
        report.append("=== Multi-Phase Analysis Report ===\n")
        report.append(f"Method: {multi_phase_result.get('method', 'unknown')}")
        if multi_phase_result.get('final_rwp') is not None:
            report.append(f"Final Rwp: {multi_phase_result['final_rwp']:.2f}%")
        report.append(f"Phases Identified: {len(identified_phases)}")
        report.append(f"Final Residue: {final_residue_fraction:.1%} of original intensity\n")
        
        phase_fractions = self.calculate_phase_fractions(multi_phase_result)
        rir_wts = multi_phase_result.get('rir_wt_percent') or self.calculate_rir_weight_percents(multi_phase_result)
        
        for i, phase_result in enumerate(identified_phases, 1):
            phase_name = phase_result['phase'].get('mineral', 'Unknown')
            fraction = phase_fractions.get(phase_name, 0)
            rir = phase_result.get('rir', phase_result.get('phase', {}).get('rir'))
            wt = rir_wts.get(phase_name)
            
            report.append(f"Phase {i}: {phase_name}")
            report.append(f"  - Match Score: {phase_result['match_score']:.3f}")
            report.append(f"  - Optimized Scaling: {phase_result['optimized_scaling']:.3f}")
            if rir is not None:
                report.append(f"  - RIR: {rir:.3f}")
            refined = self._refined_weight(multi_phase_result, phase_name)
            if refined and refined.get("weight_percent") is not None:
                report.append(
                    "  - wt%: "
                    + format_weight(
                        refined["weight_percent"], refined.get("weight_percent_esd")
                    )
                    + "%"
                )
            elif wt is not None:
                report.append(f"  - RIR wt%: {wt:.1f}%")
            else:
                report.append(f"  - Estimated Fraction: {fraction:.1%} (no RIR)")
            report.append("")

        if multi_phase_result.get('trial_history'):
            report.append("Trial history:")
            for t in multi_phase_result['trial_history']:
                status = 'ACCEPT' if t['accepted'] else 'reject'
                report.append(
                    f"  {status}: {t['phase']} Rwp={t['rwp']:.2f}% "
                    f"scale={t['scale']:.3f} corr={t['proposed_score']:.3f}"
                )
            report.append("")
            
        # Analysis quality assessment
        if final_residue_fraction < 0.05:
            report.append("Analysis Quality: Excellent - Very low residue")
        elif final_residue_fraction < 0.15:
            report.append("Analysis Quality: Good - Acceptable residue")
        elif final_residue_fraction < 0.30:
            report.append("Analysis Quality: Fair - Moderate residue remains")
        else:
            report.append("Analysis Quality: Poor - High residue suggests missing phases")
            
        return "\n".join(report)
        
    def perform_lebail_refinement(self, experimental_data: Dict, 
                                  identified_phases: List[Dict],
                                  max_iterations: int = 15,
                                  convergence_threshold: float = 1e-4,
                                  two_theta_range: Optional[Tuple[float, float]] = None,
                                  refinement_params: Optional[Dict] = None,
                                  progress_callback=None,
                                  log_callback=None,
                                  cancel_check=None) -> Dict:
        """
        Perform Le Bail refinement on identified phases
        
        Args:
            experimental_data: Experimental diffraction data with 'two_theta', 'intensity', 'wavelength'
                              IMPORTANT: Must use background-subtracted intensity data
                              Background subtraction should be performed before refinement to avoid
                              fitting the background as part of the diffraction pattern
            identified_phases: List of identified phases from sequential analysis
            max_iterations: Maximum number of refinement iterations (default: 15)
            convergence_threshold: Convergence threshold for refinement (default: 1e-5)
            two_theta_range: Optional (min, max) 2-theta range to limit refinement
            
        Returns:
            Dictionary with refinement results
        """
        try:
            # Initialize Le Bail engine
            self.lebail_engine = LeBailRefinement()
            self.lebail_engine.progress_callback = progress_callback
            self.lebail_engine.log_callback = log_callback
            self.lebail_engine.cancel_check = cancel_check


            # Set experimental data
            errors = experimental_data.get('errors')
            if errors is None:
                # Estimate errors as sqrt(intensity) for Poisson statistics
                errors = np.sqrt(np.maximum(experimental_data['intensity'], 1))
                
            # Set experimental data WITHOUT range filtering
            # The range will be applied in refine_phases() to avoid double-filtering
            self.lebail_engine.set_experimental_data(
                experimental_data['two_theta'],
                experimental_data['intensity'],
                errors,
                wavelength=experimental_data.get('wavelength'),
                background_seed=experimental_data.get('background_seed'),
            )
            
            params = refinement_params or {}
            # Values a previous refinement arrived at, keyed by phase name. A
            # parameter whose refine flag has since been turned off is then held
            # at the value it reached rather than snapping back to a default,
            # which is what makes it possible to refine in stages: free a term,
            # let it settle, fix it, and move on to the next.
            carried = params.get('carry_over') or {}

            # Per-phase overrides, keyed by mineral name. Everything below is a
            # default that an entry here replaces, so one phase can refine a
            # term its neighbour holds fixed -- chlorite needs its asymmetry
            # free while the quartz beside it does not.
            overrides = params.get('phase_overrides') or {}

            # Add identified phases to refinement
            for phase_result in identified_phases:
                phase_data = {
                    'phase': phase_result['phase'],
                    'theoretical_peaks': phase_result['theoretical_peaks']
                }

                info = phase_result.get('phase') or {}
                name = info.get('mineral') or info.get('mineral_name') or ''
                previous = carried.get(name) or {}

                def carry(key, fallback):
                    value = previous.get(key)
                    return fallback if value is None else value

                # Instrument widths seed the global profile; the last phase to
                # pass them wins, which is harmless because every caller hands
                # the same values to every phase.
                initial_params = {
                    'scale_factor': carry(
                        'scale_factor', phase_result.get('optimized_scaling', 1.0)
                    ),
                    'u_param': params.get('initial_u', 0.005),
                    'v_param': params.get('initial_v', 0.0),
                    'w_param': params.get('initial_w', 0.005),
                    'crystallite_size': carry(
                        'crystallite_size', params.get('crystallite_size', 1.0)
                    ),
                    'microstrain': carry(
                        'microstrain', params.get('microstrain', 1000.0)
                    ),
                    'asymmetry': carry('asymmetry', 0.0),
                    'lattice_scale': carry('lattice_scale', 1.0),
                    # The whole cell, so a run that refined a and c apart starts
                    # where it left off rather than at a single dilation
                    'unit_cell': carry('unit_cell', None),
                    'absorption': carry('absorption', 0.0),
                    'harmonic_coeffs': carry('harmonic_coeffs', []),
                    'zero_shift': 0.0,
                    'refine_cell': params.get('refine_cell', True),
                    'refine_profile': params.get('refine_profile', True),
                    'refine_size': params.get('refine_size', False),
                    'refine_strain': params.get('refine_strain', True),
                    'refine_asymmetry': params.get('refine_asymmetry', False),
                    'refine_scale': True,
                    'refine_intensities': params.get('refine_intensities', False),
                    'refine_absorption': params.get('refine_absorption', False),
                    'refine_harmonics': params.get('refine_harmonics', False),
                    'harmonic_order': params.get('harmonic_order', 0),
                    'max_scale_bound': params.get('max_scale', 10.0)
                }

                override = overrides.get(name) or {}
                initial_params.update(override)
                # A pinned parameter must not also be refined, whatever flag
                # arrived with it; the lock is what the user actually asked for.
                for locked in initial_params.get('_locked') or ():
                    initial_params[f'refine_{locked}'] = False

                self.lebail_engine.add_phase(phase_data, initial_params)

            settings = refinement_params or {}
            # Callers that want quantification ask for 'fixed' explicitly; the
            # older tabs keep the classic extraction behaviour
            self.lebail_engine.intensity_model = settings.get('intensity_model', 'extract')
            self.lebail_engine.fit_peak_regions_only = bool(
                settings.get('fit_peak_regions_only', False)
            )

            globals_ = {
                'refine_zero_shift': settings.get('refine_zero_shift', True),
                'refine_displacement': settings.get('refine_displacement', False),
                'refine_instrument_profile': settings.get('refine_instrument_profile', False),
                'refine_axial_asymmetry': settings.get('refine_axial_asymmetry', False),
                'refine_background': settings.get('refine_background', False),
                'background_order': int(settings.get('background_order', 3) or 3),
                'alpha2_ratio': float(settings.get('alpha2_ratio', 0.0) or 0.0),
                'refine_alpha2_ratio': settings.get('refine_alpha2_ratio', False),
            }
            # Starting values carried over from a previous run. This has to come
            # after add_phase, which seeds the instrument widths from the
            # per-phase initial_u/v/w.
            for key in ('zero_shift', 'displacement', 'u_param', 'v_param', 'w_param',
                        'axial_asymmetry', 'alpha2_ratio', 'background_coeffs', 'background_order'):
                value = (settings.get('carry_globals') or {}).get(key)
                if value is None:
                    continue
                if key == 'background_coeffs':
                    globals_[key] = list(value)
                elif key == 'background_order':
                    globals_[key] = int(value)
                else:
                    globals_[key] = float(value)
            self.lebail_engine.set_global_parameters(**globals_)

            # Perform refinement (reduced iterations for performance)
            refinement_results = self.lebail_engine.refine_phases(
                max_iterations=max_iterations,
                convergence_threshold=convergence_threshold,
                two_theta_range=two_theta_range
            )
            
            # Generate report
            refinement_report = self.lebail_engine.generate_refinement_report()
            
            # Get refined phases for future searches
            refined_phases = self.lebail_engine.get_refined_phases_for_search()
            
            # Cache refined phases for ultra-fast searching
            for refined_phase in refined_phases:
                # Handle different phase data structures
                if 'phase' in refined_phase:
                    phase_id = refined_phase['phase'].get('id')
                else:
                    phase_id = refined_phase.get('id')
                    
                if phase_id:
                    self.refined_phases_cache[phase_id] = refined_phase
                    
            print("Le Bail refinement completed successfully")
            print(f"Final Rwp: {refinement_results['final_r_factors']['Rwp']:.3f}%")
            
            return {
                'success': True,
                'cancelled': bool(refinement_results.get('cancelled')),
                'refinement_results': refinement_results,
                'refinement_report': refinement_report,
                'refined_phases': refined_phases,
                'r_factors': refinement_results['final_r_factors']
            }
            
        except Exception as e:
            print(f"Le Bail refinement failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'refinement_results': None,
                'refined_phases': []
            }
            
    def get_refined_phases_for_search(self) -> List[Dict]:
        """
        Get cached refined phases optimized for ultra-fast pattern searching
        
        Returns:
            List of refined phase data with optimized parameters
        """
        return list(self.refined_phases_cache.values())
        
    def update_candidate_phases_with_refinement(self, candidate_phases: List[Dict]) -> List[Dict]:
        """
        Update candidate phases with refined parameters from previous analyses
        
        Args:
            candidate_phases: Original candidate phases from database search
            
        Returns:
            Updated candidate phases with refined parameters where available
        """
        updated_phases = []
        
        for phase in candidate_phases:
            # Handle different phase data structures
            if 'phase' in phase:
                # Database search format: {'phase': {'id': ...}, ...}
                phase_id = phase['phase'].get('id')
            else:
                # Pattern search format: {'id': ..., ...}
                phase_id = phase.get('id')
            
            # Check if we have refined parameters for this phase
            if phase_id in self.refined_phases_cache:
                refined_phase = self.refined_phases_cache[phase_id]
                
                # Create updated phase with refined parameters
                updated_phase = phase.copy()
                updated_phase['theoretical_peaks'] = refined_phase['theoretical_peaks']
                updated_phase['refinement_quality'] = refined_phase['refinement_quality']
                updated_phase['search_priority'] = refined_phase['search_priority']
                updated_phase['refined'] = True
                
                # Get phase name for logging
                if 'phase' in phase:
                    phase_name = phase['phase'].get('mineral', 'Unknown')
                else:
                    phase_name = phase.get('mineral', 'Unknown')
                    
                print(f"Using refined parameters for {phase_name}")
                updated_phases.append(updated_phase)
            else:
                # Use original phase data
                updated_phase = phase.copy()
                updated_phase['refined'] = False
                updated_phases.append(updated_phase)
                
        # Sort by search priority (refined phases with good fits first)
        updated_phases.sort(
            key=lambda x: (x.get('refined', False), x.get('search_priority', 0)), 
            reverse=True
        )
        
        return updated_phases
        
    def clear_refined_cache(self):
        """Clear the refined phases cache"""
        self.refined_phases_cache.clear()
        print("Refined phases cache cleared")
