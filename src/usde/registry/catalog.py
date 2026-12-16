"""The 40 scientific discovery modules of the master specification.

Each entry maps a stable module id to the Python class implementing it. The
registry imports classes lazily; an entry whose class cannot be imported is
reported as ``planned`` (no code) or ``unavailable`` (import error), never as
operational.
"""

from __future__ import annotations

CATEGORIES = {
    "pattern_and_structure": "Domain I: Pattern and structural discovery",
    "mathematical_and_physical_law": "Domain II: Mathematical and physical law discovery",
    "causal_and_mechanistic": "Domain III: Causal and mechanistic discovery",
    "complex_systems_and_dynamics": "Domain IV: Complex systems and dynamical discovery",
    "autonomous_scientific_intelligence": "Domain V: Autonomous scientific intelligence",
}

# (number, id, name, category, "package.module:Class")
MODULES: list[tuple[int, str, str, str, str]] = [
    (1, "pattern_discovery", "Pattern Discovery Engine", "pattern_and_structure", "usde.discovery.patterns.pattern:PatternDiscovery"),
    (2, "structural_discovery", "Structural Discovery Engine", "pattern_and_structure", "usde.discovery.patterns.structural:StructuralDiscovery"),
    (3, "latent_structure_discovery", "Latent Structure Discovery Engine", "pattern_and_structure", "usde.discovery.patterns.latent:LatentStructureDiscovery"),
    (4, "network_discovery", "Network Discovery Engine", "pattern_and_structure", "usde.discovery.patterns.network:NetworkDiscovery"),
    (5, "topological_discovery", "Topological Discovery Engine", "pattern_and_structure", "usde.discovery.patterns.topological:TopologicalDiscovery"),
    (6, "hierarchical_discovery", "Hierarchical Discovery Engine", "pattern_and_structure", "usde.discovery.patterns.hierarchical:HierarchicalDiscovery"),
    (7, "spatial_discovery", "Spatial Discovery Engine", "pattern_and_structure", "usde.discovery.patterns.spatial:SpatialDiscovery"),
    (8, "temporal_discovery", "Temporal Discovery Engine", "pattern_and_structure", "usde.discovery.patterns.temporal:TemporalDiscovery"),
    (9, "symbolic_regression", "Symbolic Regression Engine", "mathematical_and_physical_law", "usde.discovery.mathematics.symbolic_regression:SymbolicRegression"),
    (10, "equation_discovery", "Equation Discovery Engine", "mathematical_and_physical_law", "usde.discovery.mathematics.equation:EquationDiscovery"),
    (11, "differential_equation_discovery", "Differential Equation Discovery Engine", "mathematical_and_physical_law", "usde.discovery.mathematics.differential:DifferentialEquationDiscovery"),
    (12, "invariant_discovery", "Invariant Discovery Engine", "mathematical_and_physical_law", "usde.discovery.mathematics.invariants:InvariantDiscovery"),
    (13, "conservation_law_discovery", "Conservation Law Discovery Engine", "mathematical_and_physical_law", "usde.discovery.mathematics.invariants:ConservationLawDiscovery"),
    (14, "symmetry_discovery", "Symmetry Discovery Engine", "mathematical_and_physical_law", "usde.discovery.mathematics.symmetry:SymmetryDiscovery"),
    (15, "scaling_law_discovery", "Scaling Law Discovery Engine", "mathematical_and_physical_law", "usde.discovery.mathematics.scaling:ScalingLawDiscovery"),
    (16, "parameter_discovery", "Parameter Discovery Engine", "mathematical_and_physical_law", "usde.discovery.mathematics.parameters:ParameterDiscovery"),
    (17, "causal_discovery", "Causal Discovery Engine", "causal_and_mechanistic", "usde.discovery.causality.causal:CausalDiscovery"),
    (18, "mechanism_discovery", "Mechanism Discovery Engine", "causal_and_mechanistic", "usde.discovery.causality.mechanism:MechanismDiscovery"),
    (19, "bayesian_inference", "Bayesian Inference Engine", "causal_and_mechanistic", "usde.discovery.causality.bayesian:BayesianInference"),
    (20, "statistical_discovery", "Statistical Discovery Engine", "causal_and_mechanistic", "usde.discovery.causality.statistical:StatisticalDiscovery"),
    (21, "system_identification", "System Identification Engine", "causal_and_mechanistic", "usde.discovery.causality.sysid:SystemIdentification"),
    (22, "counterfactual_inference", "Counterfactual Inference Engine", "causal_and_mechanistic", "usde.discovery.causality.counterfactual:CounterfactualInference"),
    (23, "intervention_discovery", "Intervention Discovery Engine", "causal_and_mechanistic", "usde.discovery.causality.intervention:InterventionDiscovery"),
    (24, "dependency_discovery", "Dependency Discovery Engine", "causal_and_mechanistic", "usde.discovery.causality.dependency:DependencyDiscovery"),
    (25, "dynamical_systems_discovery", "Dynamical Systems Discovery Engine", "complex_systems_and_dynamics", "usde.discovery.complex_systems.dynamical:DynamicalSystemsDiscovery"),
    (26, "emergence_discovery", "Emergence Discovery Engine", "complex_systems_and_dynamics", "usde.discovery.complex_systems.emergence:EmergenceDiscovery"),
    (27, "phase_transition_discovery", "Phase Transition Discovery Engine", "complex_systems_and_dynamics", "usde.discovery.complex_systems.phase_transition:PhaseTransitionDiscovery"),
    (28, "multiscale_discovery", "Multiscale Discovery Engine", "complex_systems_and_dynamics", "usde.discovery.complex_systems.multiscale:MultiscaleDiscovery"),
    (29, "propagation_discovery", "Propagation Discovery Engine", "complex_systems_and_dynamics", "usde.discovery.complex_systems.propagation:PropagationDiscovery"),
    (30, "feedback_loop_discovery", "Feedback Loop Discovery Engine", "complex_systems_and_dynamics", "usde.discovery.complex_systems.feedback:FeedbackLoopDiscovery"),
    (31, "regime_discovery", "Regime Discovery Engine", "complex_systems_and_dynamics", "usde.discovery.complex_systems.regime:RegimeDiscovery"),
    (32, "anomaly_discovery", "Anomaly Discovery Engine", "complex_systems_and_dynamics", "usde.discovery.complex_systems.anomaly:AnomalyDiscovery"),
    (33, "hypothesis_generation", "Hypothesis Generation Engine", "autonomous_scientific_intelligence", "usde.discovery.autonomous_science.hypotheses:HypothesisGeneration"),
    (34, "automated_model_discovery", "Automated Model Discovery Engine", "autonomous_scientific_intelligence", "usde.discovery.autonomous_science.automodel:AutomatedModelDiscovery"),
    (35, "experimental_design", "Experimental Design Engine", "autonomous_scientific_intelligence", "usde.discovery.autonomous_science.experimental_design:ExperimentalDesign"),
    (36, "simulation_based_inference", "Simulation-Based Inference Engine", "autonomous_scientific_intelligence", "usde.discovery.autonomous_science.sbi:SimulationBasedInference"),
    (37, "scientific_validation", "Scientific Validation Engine", "autonomous_scientific_intelligence", "usde.discovery.autonomous_science.validation:ScientificValidation"),
    (38, "cross_domain_discovery", "Cross-Domain Discovery Engine", "autonomous_scientific_intelligence", "usde.discovery.autonomous_science.cross_domain:CrossDomainDiscovery"),
    (39, "theory_synthesis", "Theory Synthesis Engine", "autonomous_scientific_intelligence", "usde.discovery.autonomous_science.theory:TheorySynthesis"),
    (40, "autonomous_reasoning", "Autonomous Scientific Reasoning Engine", "autonomous_scientific_intelligence", "usde.discovery.autonomous_science.reasoning:AutonomousReasoning"),
]
