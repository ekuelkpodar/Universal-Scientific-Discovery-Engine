/**
 * Guided examples for first-time users. Each pairs a bundled demo dataset with a module and request.
 * The cards state only the question and the method: results are produced by a real run, never written here.
 */
export interface GuidedExample {
  id: string;
  question: string;
  field: string;
  demo: string;
  module: string;
  method: string;
  /** What the method looks for, in plain language. */
  explains: string;
  request: { target_variables?: string[]; feature_variables?: string[]; time_variable?: string };
}

export const GUIDED_EXAMPLES: GuidedExample[] = [
  {
    id: "growth",
    question: "How does this population grow?",
    field: "Ecology",
    demo: "logistic_growth",
    module: "differential_equation_discovery",
    method: "Equation discovery (sparse regression)",
    explains: "Looks for the simplest rate equation dN/dt = f(N) that predicts the data it was not fitted on.",
    request: { target_variables: ["N"], time_variable: "t" },
  },
  {
    id: "free-fall",
    question: "What formula does a falling object follow?",
    field: "Physics",
    demo: "free_fall",
    module: "symbolic_regression",
    method: "Symbolic regression",
    explains: "Searches over candidate formulas for height(t) and keeps the one that predicts held-out points.",
    request: { target_variables: ["height"], feature_variables: ["t"] },
  },
  {
    id: "pendulum",
    question: "How does a pendulum's period depend on its length?",
    field: "Physics",
    demo: "pendulum_periods",
    module: "symbolic_regression",
    method: "Symbolic regression",
    explains: "Tests power laws and other simple forms, then reports held-out accuracy for the best one.",
    request: { target_variables: ["period"], feature_variables: ["length"] },
  },
  {
    id: "predator-prey",
    question: "How do predators and prey affect each other?",
    field: "Ecology",
    demo: "predator_prey",
    module: "differential_equation_discovery",
    method: "Equation discovery (sparse regression)",
    explains: "Recovers coupled rate equations for both species and checks them on held-out time windows.",
    request: { time_variable: "t" },
  },
];
